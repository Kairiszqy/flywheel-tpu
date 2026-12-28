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

"""Paged index scoring for MiniMax Sparse Attention."""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.core.tpu import NUM_LANES
from flywheel_tpu.softmax_attention.config import NT_DIM_NUMBERS
from flywheel_tpu.sparse_attention.msa.common import PAGE_SIZE

MIN_QUERY_ROWS = 16
MAX_QUERY_ROWS = 128
PAGES_PER_TILE = 8
DECODE_QUERY_ROWS = 512
DECODE_PAGES_PER_TILE = 32
PREFILL_QUERY_ROWS = 2048
PREFILL_PAGES_PER_TILE = 24
TOP_K_ROWS_PER_TILE = 64


def indexer_kernel(
    q_ref,
    positions_ref,
    last_page_ref,
    table_ref,
    keys_hbm_ref,
    scores_ref,
    keys_ref,
    sem,
    *,
    pages_per_tile,
    unroll_copies,
):
    """Gather a page tile and reduce its token scores to one max per page."""
    first_page = pl.program_id(2) * pages_per_tile
    live_slots = jnp.clip(
        last_page_ref[0, 0] - first_page + 1, 0, pages_per_tile
    )

    def start_copy(slot, state):
        live_mask, count = state
        physical = table_ref[0, slot]
        valid = (
            (slot < live_slots)
            & (physical >= 0)
            & (physical < keys_hbm_ref.shape[0])
        )

        @pl.when(valid)
        def _():
            dst = keys_ref.at[pl.ds(slot * PAGE_SIZE, PAGE_SIZE)]
            pltpu.make_async_copy(keys_hbm_ref.at[physical], dst, sem).start()

        return live_mask | (valid.astype(jnp.int32) << slot), count + valid

    live_mask, count = lax.fori_loop(
        0,
        pages_per_tile if unroll_copies else live_slots,
        start_copy,
        (0, 0),
        unroll=True if unroll_copies else None,
    )

    def score_pages():
        # All copies signal the same semaphore. A count-sized view accounts
        # for the total transfer even when the occupied slots have holes.
        copied = keys_ref.at[pl.ds(0, count * PAGE_SIZE)]
        pltpu.make_async_copy(copied, copied, sem).wait()
        logits = lax.dot_general(
            q_ref[...],
            keys_ref[...],
            NT_DIM_NUMBERS,
            preferred_element_type=jnp.float32,
        )
        slots = jnp.arange(pages_per_tile, dtype=jnp.int32)[None, :]
        live = (live_mask & (1 << slots)) != 0
        logical = first_page + slots
        page_scores = jnp.concatenate(
            [
                logits[:, start : start + PAGE_SIZE].max(axis=1, keepdims=True)
                for start in range(0, pages_per_tile * PAGE_SIZE, PAGE_SIZE)
            ],
            axis=1,
        )
        # Earlier pages are fully visible. The local page is reserved
        # independently of its token logits, so causality is a page mask.
        local_page = positions_ref[...] // PAGE_SIZE
        return jnp.where(
            live & (logical <= local_page),
            jnp.where(logical == local_page, jnp.inf, page_scores),
            -jnp.inf,
        )

    scores_ref[...] = lax.cond(
        count > 0,
        score_pages,
        lambda: jnp.full(scores_ref.shape, -jnp.inf, jnp.float32),
    )


def indexer_scores_pallas(
    index_q: jax.Array,
    index_k_cache: jax.Array,
    query_positions: jax.Array,
    block_table: jax.Array,
    *,
    interpret: bool,
) -> jax.Array:
    """Return FP32 causal max scores indexed by logical page."""
    batch, tokens, groups, index_dim = index_q.shape
    rows = tokens * groups
    num_pages = block_table.shape[1]
    decode = tokens == 1
    wide_pages = DECODE_PAGES_PER_TILE if decode else PREFILL_PAGES_PER_TILE
    wide_rows = DECODE_QUERY_ROWS if decode else PREFILL_QUERY_ROWS
    # Decode amortizes DMA setup. Prefill reuses each 24-page key tile
    # across up to 2048 query rows on devices with enough VMEM.
    wide = (
        not interpret
        and index_dim == NUM_LANES
        and num_pages >= wide_pages
        and (decode or rows >= MAX_QUERY_ROWS)
        and pltpu.get_tpu_info().vmem_capacity_bytes >= 32 * 1024**2
    )
    pages_per_tile = wide_pages if wide else PAGES_PER_TILE
    max_query_rows = wide_rows if wide else MAX_QUERY_ROWS
    query_rows = min(
        max_query_rows, max(MIN_QUERY_ROWS, pl.next_power_of_2(rows))
    )
    query_tiles = pl.cdiv(rows, query_rows)
    page_tiles = pl.cdiv(num_pages, pages_per_tile)
    padded_rows = query_tiles * query_rows
    # All KV heads share index keys, so a query tile can contain heads from
    # several tokens and reuse each loaded page across all its rows.
    q = jnp.pad(
        index_q.reshape(batch, rows, index_dim),
        ((0, 0), (0, padded_rows - rows), (0, 0)),
    )

    positions = jnp.where(
        (query_positions >= 0) & (query_positions // PAGE_SIZE < num_pages),
        query_positions,
        -1,
    )
    positions = jnp.pad(
        jnp.repeat(positions, groups, axis=1),
        ((0, 0), (0, padded_rows - rows)),
        constant_values=-1,
    )
    last_pages = positions.reshape(batch, query_tiles, query_rows).max(-1)
    last_pages = (last_pages // PAGE_SIZE)[..., None, None]
    table = jnp.pad(
        block_table,
        ((0, 0), (0, page_tiles * pages_per_tile - num_pages)),
        constant_values=-1,
    ).reshape(batch, page_tiles, 1, pages_per_tile)

    scores = pl.pallas_call(
        functools.partial(
            indexer_kernel,
            pages_per_tile=pages_per_tile,
            unroll_copies=wide,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(batch, query_tiles, page_tiles),
            in_specs=[
                pl.BlockSpec(
                    (None, query_rows, index_dim),
                    lambda request, query_tile, _: (request, query_tile, 0),
                ),
                pl.BlockSpec(
                    (None, query_rows, 1),
                    lambda request, query_tile, _: (request, query_tile, 0),
                ),
                pl.BlockSpec(
                    (None, None, 1, 1),
                    lambda request, query_tile, _: (request, query_tile, 0, 0),
                    memory_space=pltpu.SMEM,
                ),
                pl.BlockSpec(
                    (None, None, 1, pages_per_tile),
                    lambda request, _, page_tile: (request, page_tile, 0, 0),
                    memory_space=pltpu.SMEM,
                ),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(
                (None, None, query_rows, pages_per_tile),
                lambda request, query_tile, page_tile: (
                    request,
                    page_tile,
                    query_tile,
                    0,
                ),
            ),
            scratch_shapes=(
                pltpu.VMEM(
                    (pages_per_tile * PAGE_SIZE, index_dim), index_k_cache.dtype
                ),
                pltpu.SemaphoreType.DMA,
            ),
        ),
        out_shape=jax.ShapeDtypeStruct(
            (batch, page_tiles, padded_rows, pages_per_tile), jnp.float32
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel")
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="msa_indexer_scores",
    )(q, positions[..., None], last_pages, table, index_k_cache)
    scores = scores.transpose(0, 2, 1, 3).reshape(batch, padded_rows, -1)
    return scores[:, :rows, :num_pages].reshape(
        batch, tokens, groups, num_pages
    )


def indexer_top_k_pallas(scores, k, *, interpret=False):
    """Select a small ordered top-k with reductions over many rows at once."""
    shape = scores.shape
    rows_per_tile = TOP_K_ROWS_PER_TILE
    width = shape[-1]
    padded_width = pl.cdiv(width, NUM_LANES) * NUM_LANES
    scores = scores.reshape(-1, width)
    rows = scores.shape[0]
    scores = jnp.pad(
        scores,
        ((0, -rows % rows_per_tile), (0, padded_width - width)),
        constant_values=-jnp.inf,
    )

    def select_rows(scores_ref, result_ref):
        pages = jnp.arange(padded_width, dtype=jnp.int32)[None, :]
        ranks = jnp.arange(k, dtype=jnp.int32)[None, :]
        bits = lax.bitcast_convert_type(scores_ref[...], jnp.int32)
        # Signed integer order on these keys matches XLA's float total order,
        # including the order of signed zeros. NaNs occupy their sorted slots
        # and are mapped to -1 by the same validity rule as the XLA path.
        keys = bits ^ jnp.where(bits < 0, 0x7FFF_FFFF, 0)
        pos_inf = lax.bitcast_convert_type(jnp.float32(jnp.inf), jnp.int32)
        masked_key = jnp.iinfo(jnp.int32).min

        def extract(rank, state):
            remaining, selected = state
            best = remaining.max(axis=1, keepdims=True)
            # Resolve ties by logical page, including across vector tiles.
            page = jnp.where(remaining == best, pages, padded_width).min(
                axis=1, keepdims=True
            )
            remaining = jnp.where(pages == page, masked_key, remaining)
            picked = jnp.where((best > ~pos_inf) & (best <= pos_inf), page, -1)
            return remaining, jnp.where(ranks == rank, picked, selected)

        _, selected = lax.fori_loop(
            0,
            k,
            extract,
            (keys, jnp.full((rows_per_tile, k), -1, jnp.int32)),
        )
        result_ref[...] = selected

    selected = pl.pallas_call(
        select_rows,
        grid=(scores.shape[0] // rows_per_tile,),
        in_specs=(
            pl.BlockSpec((rows_per_tile, padded_width), lambda i: (i, 0)),
        ),
        out_specs=pl.BlockSpec((rows_per_tile, k), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((scores.shape[0], k), jnp.int32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="msa_indexer_top_k",
    )(scores)
    return selected[:rows].reshape(*shape[:-1], k)
