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

"""Measure MiniMax-M3 main attention with precomputed page schedules."""

import argparse
from contextlib import ExitStack
import functools
import itertools
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.sparse_attention.bench_msa_indexer import acquire_shared_tpu
from flywheel_tpu.sparse_attention.msa.attention import flash_msa_m3
from flywheel_tpu.sparse_attention.msa.common import PAGE_SIZE
from flywheel_tpu.sparse_attention.msa.indexer import select_msa_blocks
from flywheel_tpu.sparse_attention.msa.kernels.attention import (
    V6E_RESIDENT_BLOCKS_PER_PROGRAM,
    V6E_RESIDENT_QUERY_BLOCK,
    msa_attention_pallas,
)
from flywheel_tpu.sparse_attention.msa.routing import (
    msa_page_schedule,
    msa_schedule_from_selection,
)


def make_inputs(tokens, context):
    """Build fixed-seed BF16 projections and a shuffled physical cache."""
    rng = np.random.default_rng(27)
    pages = (context + PAGE_SIZE - 1) // PAGE_SIZE

    def sample(shape):
        return jnp.asarray(
            rng.standard_normal(shape, dtype=np.float32), jnp.bfloat16
        )

    return (
        sample((1, tokens, 64, 128)),
        sample((pages, 4, PAGE_SIZE, 128)),
        sample((pages, 4, PAGE_SIZE, 128)),
        sample((1, tokens, 4, 128)),
        sample((pages, PAGE_SIZE, 128)),
        jnp.arange(context - tokens, context, dtype=jnp.int32)[None],
        jnp.asarray(rng.permutation(pages), dtype=jnp.int32)[None],
    )


def page_reuse(schedule):
    """Count references and unique pages per query block and KV group."""
    tokens, groups, _, _ = schedule.shape
    results = {}
    for width in (2, 4, 8, 16, 32):
        if width > tokens:
            continue
        references = unique = 0
        for start in range(0, tokens, width):
            for group in range(groups):
                block = schedule[start : start + width, group]
                pages = block[..., 0][block[..., 1] > 0]
                references += pages.size
                unique += np.unique(pages).size
        results[width] = {
            "references": references,
            "unique_pages": unique,
            "reuse_factor": references / unique if unique else 0,
        }
    return results


def trace_calls(calls, warm_iters, samples, trace_dir):
    """Measure medians for device modules and their recurring XLA ops."""
    compiled = {}
    for name, (fn, operands) in calls.items():
        fn.__name__ = name
        exe = jax.jit(fn).lower(*operands).compile()
        for _ in range(warm_iters):
            exe(*operands).block_until_ready()
        compiled[name] = (exe, operands)
    trace_dir.mkdir(parents=True, exist_ok=True)
    with jax.profiler.trace(str(trace_dir)):
        for _ in range(samples):
            for exe, operands in compiled.values():
                output = exe(*operands)
        output.block_until_ready()
    trace = list(trace_dir.rglob("*.xplane.pb"))
    data = jax.profiler.ProfileData.from_file(str(sorted(trace)[-1]))
    plane = next(p for p in data.planes if p.name.startswith("/device:TPU:"))
    lines = {line.name: line for line in plane.lines}
    modules = sorted(
        lines["XLA Modules"].events, key=lambda event: event.start_ns
    )
    ops = list(lines["XLA Ops"].events)
    if len(modules) != samples * len(compiled):
        raise RuntimeError(
            f"Unexpected module count {len(modules)} in {trace_dir}"
        )
    result = {}
    for i, name in enumerate(compiled):
        timings = []
        for module in modules[i :: len(compiled)]:
            timing = {"device_us": module.duration_ns / 1e3}
            for op in ops:
                if (
                    op.start_ns < module.start_ns - 2
                    or op.end_ns > module.end_ns + 2
                ):
                    continue
                symbol = op.name.lstrip("%").partition(" ")[0]
                timing[symbol] = timing.get(symbol, 0) + op.duration_ns / 1e3
            timings.append(timing)
        result[name] = {
            key: median(timing.get(key, 0) for timing in timings)
            for key in timings[0]
        }
        result[name]["module"] = modules[i].name.split("(")[0]
        if name in ("main_attention", "full_msa"):
            (trace_dir / f"{name}.hlo.txt").write_text(
                compiled[name][0].as_text()
            )
    return result


def benchmark(tokens, context, samples, trace_dir):
    """Time standalone attention, page translation and the public forward."""
    inputs = make_inputs(tokens, context)
    q, k, v, index_q, index_k, positions, table = inputs
    routing_args = (index_q, index_k, positions, table)
    logical = select_msa_blocks(*routing_args, top_k=16, interpret=False)
    schedule = jax.jit(
        functools.partial(msa_page_schedule, top_k=16, interpret=False)
    )(*routing_args)
    grouped = q.reshape(tokens, 4, 16, 128)

    def main_attention(q, k, v, schedule):
        return msa_attention_pallas(
            q, k, v, schedule, sm_scale=128**-0.5, interpret=False
        )

    def page_translation(logical, positions, table):
        return msa_schedule_from_selection(
            logical, positions, table, interpret=False
        )

    def full_msa(*args):
        return flash_msa_m3(*args)

    timings = trace_calls(
        {
            "main_attention": (main_attention, (grouped, k, v, schedule)),
            "page_translation": (page_translation, (logical, positions, table)),
            "full_msa": (full_msa, inputs),
        },
        2,
        samples,
        trace_dir,
    )
    standalone = timings["main_attention"]
    main_name, main_us = next(
        (name, value)
        for name, value in standalone.items()
        if name.startswith("msa_rpa_attention")
    )
    host_schedule = np.asarray(schedule)
    lengths = host_schedule[..., 1]
    flops = 4 * 16 * 128 * int(lengths.sum())
    payload = int((lengths > 0).sum()) * PAGE_SIZE * 128 * 4
    issued = payload
    if main_name.startswith("msa_rpa_attention_resident"):
        program_tokens = (
            V6E_RESIDENT_QUERY_BLOCK * V6E_RESIDENT_BLOCKS_PER_PROGRAM
        )
        programs = (tokens + program_tokens - 1) // program_tokens
        issued = programs * k.size * k.dtype.itemsize * 2
    return dict(
        tokens=tokens,
        context=context,
        attention_kernel=main_name,
        main_us=main_us,
        useful_tflops=flops / (main_us * 1e6),
        effective_kv_gbps=payload / (main_us * 1e3),
        issued_kv_gbps=issued / (main_us * 1e3),
        logical_kv_bytes=payload,
        issued_kv_bytes=issued,
        page_reuse=page_reuse(host_schedule),
        trace=str(trace_dir),
        timings=timings,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--query-tokens", type=int, nargs="+", default=[1, 32, 128, 256, 512]
    )
    parser.add_argument(
        "--context-tokens", type=int, nargs="+", default=[4096, 32768, 131072]
    )
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--shared-host-locks", action="store_true")
    args = parser.parse_args()
    if (
        min(args.query_tokens) < 1
        or max(args.query_tokens) > min(args.context_tokens)
        or min(args.context_tokens) < PAGE_SIZE * 16
        or args.samples < 1
    ):
        parser.error(
            "require positive samples and query lengths and at least 16 context"
            " pages"
        )
    with ExitStack() as stack:
        if args.shared_host_locks:
            acquire_shared_tpu(stack)
        if jax.default_backend() != "tpu":
            parser.error("use JAX_PLATFORMS=tpu for native timing")
        root = args.trace_dir
        if root is None:
            root = Path(stack.enter_context(TemporaryDirectory()))
        for tokens, context in itertools.product(
            args.query_tokens, args.context_tokens
        ):
            print(
                json.dumps(
                    benchmark(
                        tokens,
                        context,
                        args.samples,
                        root / f"q{tokens}-kv{context}",
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
