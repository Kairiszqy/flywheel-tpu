# Copyright 2026 heavyball-research
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Measure the production MiniMax-M3 indexer on one TPU."""

import argparse
from contextlib import ExitStack
import fcntl
import functools
import itertools
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory, mkdtemp

import jax
import jax.numpy as jnp

from benchmarks.common.timing import time_call
from benchmarks.sparse_attention.msa_fused_indexer import fused_select
from flywheel_tpu.sparse_attention.msa.attention import (
    M3_INDEX_DIM,
    M3_KV_HEADS,
    M3_TOP_K,
)
from flywheel_tpu.sparse_attention.msa.common import PAGE_SIZE
from flywheel_tpu.sparse_attention.msa.indexer import select_msa_blocks

IMPLEMENTATIONS = (
    "baseline",
    "global-overlap",
    "global-serial",
)


def acquire_shared_tpu(stack):
    """Hold the existing CI and libtpu locks on the shared benchmark host."""
    ci = os.open("/tmp/tpu.lock", os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    stack.callback(os.close, ci)
    fcntl.flock(ci, fcntl.LOCK_EX | fcntl.LOCK_NB)
    tpu = os.open(
        "/tmp/libtpu_lockfile", os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW
    )
    stack.callback(os.close, tpu)
    fcntl.flock(tpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
    fcntl.lockf(tpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ["ALLOW_MULTIPLE_LIBTPU_LOAD"] = "1"


def make_inputs(tokens, context):
    """Generate index queries at the end of a shuffled paged cache."""
    pages = (context + PAGE_SIZE - 1) // PAGE_SIZE
    query_key, cache_key, table_key = jax.random.split(jax.random.key(27), 3)
    q = jax.random.randint(
        query_key, (1, tokens, M3_KV_HEADS, M3_INDEX_DIM), -8, 9
    ).astype(jnp.bfloat16)
    k = jax.random.randint(
        cache_key, (pages, PAGE_SIZE, M3_INDEX_DIM), -8, 9
    ).astype(jnp.bfloat16)
    positions = jnp.arange(context - tokens, context, dtype=jnp.int32)[None]
    table = jax.random.permutation(table_key, pages).astype(jnp.int32)[None]
    return jax.block_until_ready((q, k, positions, table))


def trace_times(run, inputs, repeats, trace_dir, module_name):
    """Read median device times for routing and its Pallas calls."""
    with jax.profiler.trace(str(trace_dir)):
        for _ in range(repeats):
            output = run(*inputs)
        output.block_until_ready()
    trace_file = next(trace_dir.rglob("*.xplane.pb"), None)
    if trace_file is None:
        raise RuntimeError(f"No XPlane capture in {trace_dir}")
    profile = jax.profiler.ProfileData.from_file(str(trace_file))
    plane = next(
        (p for p in profile.planes if p.name.startswith("/device:TPU:")), None
    )
    if plane is None:
        raise RuntimeError(f"No TPU events in {trace_file}")
    routing = [
        event.duration_ns / 1000
        for line in plane.lines
        if line.name == "XLA Modules"
        for event in line.events
        if event.name.startswith(f"jit_{module_name}(")
    ]
    ops = [
        (event.name.lstrip("%").partition(" ")[0], event.duration_ns / 1000)
        for line in plane.lines
        if line.name == "XLA Ops"
        for event in line.events
    ]

    def stage_time(*op_names):
        times = [
            us for symbol, us in ops if symbol.partition(".")[0] in op_names
        ]
        if len(times) not in (0, repeats):
            raise RuntimeError(f"Incomplete trace of {op_names} in {trace_dir}")
        return median(times) if times else None

    if len(routing) != repeats:
        raise RuntimeError(f"Incomplete routing trace in {trace_dir}")
    return (
        median(routing),
        stage_time("msa_indexer_scores"),
        stage_time("msa_indexer_top_k"),
        stage_time(
            "msa_indexer_global_overlap",
            "msa_indexer_global_serial",
        ),
    )


def benchmark(tokens, context, trace_iters, trace_dir, implementation):
    """Print warm latency and useful matmul TFLOP/s for one workload."""
    inputs = make_inputs(tokens, context)
    if implementation == "baseline":
        run = functools.partial(
            select_msa_blocks, top_k=M3_TOP_K, interpret=False
        )
        module_name = "select_msa_blocks"
    else:
        run = jax.jit(
            functools.partial(
                fused_select,
                k=M3_TOP_K,
                interpret=False,
                interleave=implementation == "global-overlap",
            )
        )
        module_name = "fused_select"
    timing, _ = time_call(lambda state: (run(*state), state), inputs)
    prefix = f"q{tokens}-kv{context}-"
    if trace_dir is None:
        with TemporaryDirectory(prefix=prefix) as tmp:
            routing, scoring, top_k, fused = trace_times(
                run, inputs, trace_iters, Path(tmp), module_name
            )
    else:
        capture = Path(mkdtemp(prefix=prefix, dir=trace_dir))
        routing, scoring, top_k, fused = trace_times(
            run, inputs, trace_iters, capture, module_name
        )

    visible = sum(range(context - tokens + 1, context + 1))
    flops = 2 * M3_KV_HEADS * M3_INDEX_DIM * visible
    score = (
        f"{scoring:8.1f} {flops / (scoring * 1e6):13.2f}"
        if scoring is not None
        else f"{'—':>8} {'—':>13}"
    )
    selection = f"{top_k:8.1f}" if top_k is not None else f"{'—':>8}"
    streaming = f"{fused:8.1f}" if fused is not None else f"{'—':>8}"
    optional_stage = f" {streaming}" if implementation != "baseline" else ""
    print(
        f"{tokens:>7} {context:>8} {timing['median_ms'] * 1000:>9.1f}"
        f" {routing:>9.1f} {flops / (routing * 1e6):>13.2f} {score}"
        f" {selection}{optional_stage}",
        flush=True,
    )


def main():
    """Run the requested prefill and decode shapes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-tokens", nargs="+", type=int, default=[1, 512])
    parser.add_argument(
        "--context-tokens", nargs="+", type=int, default=[131072]
    )
    parser.add_argument("--trace-iters", type=int, default=20)
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--shared-host-locks", action="store_true")
    parser.add_argument(
        "--implementation", choices=IMPLEMENTATIONS, default="baseline"
    )
    args = parser.parse_args()
    if min(args.query_tokens) < 1 or max(args.query_tokens) > min(
        args.context_tokens
    ):
        parser.error("query tokens must be positive and fit the context")
    if min(args.context_tokens) <= (M3_TOP_K - 1) * PAGE_SIZE:
        parser.error(f"context must contain at least {M3_TOP_K} pages")
    if args.trace_iters < 1:
        parser.error("trace iterations must be positive")
    if args.trace_dir is not None:
        args.trace_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        if args.shared_host_locks:
            try:
                acquire_shared_tpu(stack)
            except BlockingIOError:
                parser.exit(1, "The shared TPU is in use.\n")
        if jax.default_backend() != "tpu":
            parser.error("use JAX_PLATFORMS=tpu for native timing")
        print(
            "  query  context   wall_us device_us route_TFLOP/s score_us"
            " score_TFLOP/s  topk_us"
            + (" fused_us" if args.implementation != "baseline" else ""),
            flush=True,
        )
        for tokens, context in itertools.product(
            args.query_tokens, args.context_tokens
        ):
            benchmark(
                tokens,
                context,
                args.trace_iters,
                args.trace_dir,
                args.implementation,
            )


if __name__ == "__main__":
    main()
