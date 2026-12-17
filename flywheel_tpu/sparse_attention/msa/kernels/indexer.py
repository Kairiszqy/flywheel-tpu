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

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.softmax_attention.config import NT_DIM_NUMBERS
from flywheel_tpu.sparse_attention.msa.common import PAGE_SIZE

MIN_QUERY_ROWS = 16
MAX_QUERY_ROWS = 128
PAGES_PER_TILE = 8


def indexer_kernel(
    q_ref,
    positions_ref,
    last_page_ref,
    table_ref,
    keys_hbm_ref,
    scores_ref,
    keys_ref,
    sem,
):
    """Gather a page tile and reduce its token scores to one max per page."""
    first_page = pl.program_id(2) * PAGES_PER_TILE
    live_slots = jnp.clip(
        last_page_ref[0, 0] - first_page + 1, 0, PAGES_PER_TILE
    )

    def start_copy(slot, state):
        live_mask, count = state
        physical = table_ref[0, slot]
        valid = (physical >= 0) & (physical < keys_hbm_ref.shape[0])

        @pl.when(valid)
        def _():
            dst = keys_ref.at[pl.ds(slot * PAGE_SIZE, PAGE_SIZE)]
            pltpu.make_async_copy(keys_hbm_ref.at[physical], dst, sem).start()

        return live_mask | (valid.astype(jnp.int32) << slot), count + valid

    live_mask, count = lax.fori_loop(0, live_slots, start_copy, (0, 0))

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
        slots = jnp.arange(PAGES_PER_TILE, dtype=jnp.int32)[None, :]
        live = (live_mask & (1 << slots)) != 0
        logical = first_page + slots
        offsets = jnp.arange(PAGES_PER_TILE * PAGE_SIZE, dtype=jnp.int32)[
            None, :
        ]
        positions = positions_ref[...]
        visible = first_page * PAGE_SIZE + offsets <= positions
        logits = jnp.where(visible, logits, -jnp.inf)
        page_scores = jnp.concatenate(
            [
                logits[:, start : start + PAGE_SIZE].max(axis=1, keepdims=True)
                for start in range(0, PAGES_PER_TILE * PAGE_SIZE, PAGE_SIZE)
            ],
            axis=1,
        )
        local = logical == positions // PAGE_SIZE
        return jnp.where(live, jnp.where(local, jnp.inf, page_scores), -jnp.inf)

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
    query_rows = min(
        MAX_QUERY_ROWS, max(MIN_QUERY_ROWS, pl.next_power_of_2(rows))
    )
    query_tiles = pl.cdiv(rows, query_rows)
    page_tiles = pl.cdiv(num_pages, PAGES_PER_TILE)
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
        ((0, 0), (0, page_tiles * PAGES_PER_TILE - num_pages)),
        constant_values=-1,
    ).reshape(batch, page_tiles, 1, PAGES_PER_TILE)

    scores = pl.pallas_call(
        indexer_kernel,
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
                    (None, None, 1, PAGES_PER_TILE),
                    lambda request, _, page_tile: (request, page_tile, 0, 0),
                    memory_space=pltpu.SMEM,
                ),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(
                (None, None, query_rows, PAGES_PER_TILE),
                lambda request, query_tile, page_tile: (
                    request,
                    page_tile,
                    query_tile,
                    0,
                ),
            ),
            scratch_shapes=(
                pltpu.VMEM(
                    (PAGES_PER_TILE * PAGE_SIZE, index_dim), index_k_cache.dtype
                ),
                pltpu.SemaphoreType.DMA,
            ),
        ),
        out_shape=jax.ShapeDtypeStruct(
            (batch, page_tiles, padded_rows, PAGES_PER_TILE), jnp.float32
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
