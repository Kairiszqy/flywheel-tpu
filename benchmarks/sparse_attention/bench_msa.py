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

"""Time MiniMax Sparse Attention on paged caches and check sampled outputs."""

import argparse
import dataclasses
import functools
import itertools
import json
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.common.msa import attention_reference, select_reference, xla_indexer
from benchmarks.common.records import write_record
from benchmarks.common.timing import time_call
from flywheel_tpu.sparse_attention.msa.attention import flash_msa
from flywheel_tpu.sparse_attention.msa.cache_write import msa_cache_write
from flywheel_tpu.sparse_attention.msa.common import HEAD_DIMS, PAGE_SIZE
from flywheel_tpu.sparse_attention.msa.indexer import select_msa_blocks

OPERATIONS = ("indexer", "xla_indexer", "forward", "cache_write")


@dataclasses.dataclass(frozen=True)
class Case:
    batch_size: int
    query_tokens: int
    context_tokens: int
    kv_heads: int
    query_heads_per_kv: int
    head_dim: int
    index_dim: int
    top_k: int
    seed: int


class Inputs(NamedTuple):
    q: jax.Array
    k: jax.Array
    v: jax.Array
    index_q: jax.Array
    index_k: jax.Array
    positions: jax.Array
    table: jax.Array


def make_inputs(case):
    """Place the query chunk at the tail of a shuffled paged cache."""
    pages = (case.context_tokens + PAGE_SIZE - 1) // PAGE_SIZE
    physical_pages = case.batch_size * pages
    batch_tokens = (case.batch_size, case.query_tokens)
    kv_shape = (physical_pages, case.kv_heads, PAGE_SIZE, case.head_dim)
    keys = iter(jax.random.split(jax.random.key(case.seed), 6))

    def normal(shape):
        return jax.random.normal(next(keys), shape, dtype=jnp.bfloat16)

    def index_projection(shape):
        # Integer projections give exact FP32 scores at typical index widths.
        return jax.random.randint(next(keys), shape, -8, 9).astype(jnp.bfloat16)

    q = normal(
        (*batch_tokens, case.kv_heads * case.query_heads_per_kv, case.head_dim)
    )
    k, v = normal(kv_shape), normal(kv_shape)
    index_q = index_projection((*batch_tokens, case.kv_heads, case.index_dim))
    index_k = index_projection((physical_pages, PAGE_SIZE, case.index_dim))
    table = jax.random.permutation(
        next(keys), jnp.arange(physical_pages, dtype=jnp.int32)
    ).reshape(case.batch_size, pages)
    positions = jnp.arange(
        case.context_tokens - case.query_tokens,
        case.context_tokens,
        dtype=jnp.int32,
    )
    return Inputs(
        q,
        k,
        v,
        index_q,
        index_k,
        jnp.broadcast_to(positions, batch_tokens),
        table,
    )


def measure(fn, operands):
    """Time the supplied entry point with already initialized operands."""
    jax.block_until_ready(operands)
    return time_call(lambda arrays: (fn(*arrays), arrays), operands)


def check_cache_write(inputs, seed):
    """Time and verify writes to the three caches."""
    batch, tokens, kv_heads, index_dim = inputs.index_q.shape
    shape = (batch, tokens, kv_heads, inputs.k.shape[-1])
    k_key, v_key, index_key = jax.random.split(jax.random.key(seed), 3)
    updates = (
        jax.random.normal(k_key, shape, dtype=jnp.bfloat16),
        jax.random.normal(v_key, shape, dtype=jnp.bfloat16),
        jax.random.normal(
            index_key, (batch, tokens, index_dim), dtype=jnp.bfloat16
        ),
    )
    timing, (k, v, index_k) = measure(
        msa_cache_write,
        (
            *updates,
            inputs.k,
            inputs.v,
            inputs.index_k,
            inputs.positions,
            inputs.table,
        ),
    )
    page = jnp.take_along_axis(
        inputs.table, inputs.positions // PAGE_SIZE, axis=1
    )
    offset = inputs.positions % PAGE_SIZE
    for actual, expected in zip(
        (k[page, :, offset], v[page, :, offset], index_k[page, offset]),
        updates,
        strict=True,
    ):
        np.testing.assert_array_equal(actual, expected)
    return timing, {"checked_rows": int(inputs.positions.size)}


def reference_selection(inputs, top_k, rows):
    """Check the first and last query in the last request against NumPy."""
    physical = inputs.table[-1]
    logical_table = np.arange(physical.size, dtype=np.int32)[None, :]
    return select_reference(
        np.asarray(inputs.index_q[-1:, rows], np.float32),
        np.asarray(inputs.index_k[physical], np.float32),
        np.asarray(inputs.positions[-1:, rows]),
        logical_table,
        top_k,
    )


def check_forward(inputs, rows, blocks, output):
    """Transfer only the main K/V pages needed by the sampled rows."""
    logical = np.unique(blocks[blocks >= 0])
    table = np.full((1, inputs.table.shape[1]), -1, dtype=np.int32)
    table[0, logical] = np.arange(logical.size, dtype=np.int32)
    physical = inputs.table[-1, logical]
    expected = attention_reference(
        np.asarray(inputs.q[-1:, rows], np.float32),
        np.asarray(inputs.k[physical], np.float32),
        np.asarray(inputs.v[physical], np.float32),
        np.asarray(inputs.positions[-1:, rows]),
        table,
        blocks,
        inputs.q.shape[-1] ** -0.5,
    )
    actual = np.asarray(output[-1:, rows], np.float32)
    np.testing.assert_allclose(actual, expected, atol=0.006, rtol=0.015)
    return {"max_abs_error": float(np.max(np.abs(actual - expected)))}


def run(case, operations, interpret, output_path):
    """Measure each operation and append its checked result."""
    inputs = make_inputs(case)
    index_args = (
        inputs.index_q,
        inputs.index_k,
        inputs.positions,
        inputs.table,
    )
    rows = np.unique([0, case.query_tokens - 1])
    expected = (
        reference_selection(inputs, case.top_k, rows)
        if any(op != "cache_write" for op in operations)
        else None
    )
    index = functools.partial(
        select_msa_blocks, top_k=case.top_k, interpret=interpret
    )
    xla = jax.jit(functools.partial(xla_indexer, top_k=case.top_k))
    forward = functools.partial(
        flash_msa, top_k=case.top_k, interpret=interpret
    )
    device = jax.devices()[0]
    for operation in operations:
        checks = {"checked_rows": int(rows.size)}
        if operation == "cache_write":
            timing, checks = check_cache_write(inputs, case.seed + 1)
        elif operation == "forward":
            timing, output = measure(forward, inputs)
            checks.update(check_forward(inputs, rows, expected, output))
        else:
            timing, selection = measure(
                index if operation == "indexer" else xla, index_args
            )
            np.testing.assert_array_equal(selection[-1:, rows], expected)
        record = {
            **dataclasses.asdict(case),
            "device": device.device_kind,
            "jax_version": jax.__version__,
            "interpret": interpret,
            "mode": "decode" if case.query_tokens == 1 else "prefill",
            "operation": operation,
            "status": "ok",
            **timing,
            **checks,
            "tokens_per_s": (
                case.batch_size * case.query_tokens * 1e3 / timing["median_ms"]
            ),
        }
        print(json.dumps(record), flush=True)
        write_record(output_path, record)


def main(argv=None):
    """Run a sweep of query and context lengths on one device."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--query-tokens", type=int, nargs="+", default=[1, 128])
    parser.add_argument(
        "--context-tokens", type=int, nargs="+", default=[8192, 32768]
    )
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--query-heads-per-kv", type=int, default=4)
    parser.add_argument("--head-dim", type=int, choices=HEAD_DIMS, default=128)
    parser.add_argument("--index-dim", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--operations", nargs="+", choices=OPERATIONS, default=OPERATIONS
    )
    parser.add_argument(
        "--output", type=Path, help="Append results to this JSONL file."
    )
    parser.add_argument(
        "--interpret",
        action="store_true",
        help="Run Pallas in the TPU interpreter.",
    )
    args = parser.parse_args(argv)
    if (
        min(
            args.batch_size,
            args.kv_heads,
            args.query_heads_per_kv,
            args.index_dim,
        )
        < 1
    ):
        parser.error(
            "Batch size, head counts and index dimension must be positive."
        )
    if (
        not 0
        < min(args.query_tokens)
        <= max(args.query_tokens)
        <= min(args.context_tokens)
    ):
        parser.error(
            "Every query length must be positive and fit every context length."
        )
    if (
        not 1
        <= args.top_k
        <= (min(args.context_tokens) + PAGE_SIZE - 1) // PAGE_SIZE
    ):
        parser.error("--top-k must fit the page count of every context length.")
    if jax.default_backend() != "tpu" and not args.interpret:
        parser.error("MSA benchmark requires a TPU or --interpret.")
    for query_tokens, context_tokens in itertools.product(
        args.query_tokens, args.context_tokens
    ):
        case = Case(
            args.batch_size,
            query_tokens,
            context_tokens,
            args.kv_heads,
            args.query_heads_per_kv,
            args.head_dim,
            args.index_dim,
            args.top_k,
            args.seed,
        )
        run(case, args.operations, args.interpret, args.output)


if __name__ == "__main__":
    main()
