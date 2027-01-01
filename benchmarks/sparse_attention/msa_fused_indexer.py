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

"""Opt-in fused MSA scorer and selector for TPU v6e benchmarks."""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.softmax_attention.config import NT_DIM_NUMBERS
from flywheel_tpu.sparse_attention.msa.common import PAGE_SIZE
from flywheel_tpu.sparse_attention.msa.indexer import select_msa_blocks
from flywheel_tpu.sparse_attention.msa.kernels.indexer import (
    PAGE_MASK_BITS,
    PREFILL_MASK_WORDS,
    PREFILL_PAGES_PER_TILE,
    PREFILL_QUERY_ROWS,
    _mask_page_scores,
    _start_page_copies,
    _wait_for_pages,
    use_v6e_prefill_indexer,
)


def _float_order(bits):
    return bits ^ jnp.where(bits < 0, 0x7FFF_FFFF, 0)


def _select_candidates(scores, ids, k):
    """Return sorted FP32 scores and logical IDs, including invalid ranks."""
    keys = _float_order(lax.bitcast_convert_type(scores, jnp.int32))
    ranked = jnp.arange(k, dtype=jnp.int32)[:, None]
    max_id = jnp.iinfo(jnp.int32).max
    masked = jnp.iinfo(jnp.int32).min

    def extract(rank, state):
        remaining, result_keys, result_ids = state
        best = remaining.max(axis=0, keepdims=True)
        # For equal score keys, prefer the lower logical page ID.
        page = jnp.where(remaining == best, ids, max_id).min(
            axis=0, keepdims=True
        )
        remaining = jnp.where(ids == page, masked, remaining)
        return (
            remaining,
            jnp.where(ranked == rank, best, result_keys),
            jnp.where(ranked == rank, page, result_ids),
        )

    shape = (k, scores.shape[1])
    _, best, picked = lax.fori_loop(
        0,
        k,
        extract,
        (keys, jnp.full(shape, masked), jnp.full(shape, max_id)),
        unroll=True,
    )
    return lax.bitcast_convert_type(_float_order(best), jnp.float32), picked


def _select_final_tile(
    score_pages, store_scores, scores_ref, ids_out_ref, rows, k, *, interleave
):
    """Select a finished query stripe during the final key tile."""
    query_rows = scores_ref.shape[-1]
    pages = scores_ref.shape[0] * scores_ref.shape[1]
    ids = jnp.arange(pages, dtype=jnp.int32)[:, None]
    stripes = query_rows // rows

    def pick(scores):
        with jax.named_scope("global_top_k"):
            best, picked = _select_candidates(scores, ids, k)
            return jnp.where(best > -jnp.inf, picked, -1)

    def finish(part, _):
        query_slice = pl.ds(part * rows, rows)
        scores = scores_ref[:, :, query_slice].reshape(pages, rows)
        ids_out_ref[:, query_slice] = pick(scores)

    if interleave and stripes > 1:
        first = pl.ds(0, rows)
        store_scores(first, score_pages(first))

        def stage(part, _):
            current = pl.ds(part * rows, rows)
            previous = pl.ds((part - 1) * rows, rows)
            # Read the finished stripe before scheduling the next dot.
            # Selection and scoring use disjoint columns of the score slab.
            ready = scores_ref[:, :, previous].reshape(pages, rows)
            maxima = score_pages(current)
            selected = pick(ready)
            store_scores(current, maxima)
            ids_out_ref[:, previous] = selected

        lax.fori_loop(1, stripes, stage, None)
        finish(stripes - 1, None)
    else:

        def score(part, _):
            query_slice = pl.ds(part * rows, rows)
            store_scores(query_slice, score_pages(query_slice))

        lax.fori_loop(0, stripes, score, None)
        lax.fori_loop(0, stripes, finish, None)


def _kernel(
    q_ref,
    positions_ref,
    last_page_ref,
    table_ref,
    keys_hbm_ref,
    ids_out_ref,
    keys_ref,
    key_sem,
    key_state,
    scores_ref,
    *,
    k,
    chunk_rows,
    interleave,
):
    tile = pl.program_id(2)
    slot = tile & 1
    tile_count = table_ref.shape[0]
    query_rows = q_ref.shape[0]

    def start_keys(tile_id, buffer):
        count = 0
        for word in range(PREFILL_MASK_WORDS):
            start = word * PAGE_MASK_BITS
            mask, copied = _start_page_copies(
                table_ref.at[tile_id, 0, pl.ds(start, PAGE_MASK_BITS)],
                keys_hbm_ref,
                keys_ref.at[
                    buffer, pl.ds(start * PAGE_SIZE, PAGE_MASK_BITS * PAGE_SIZE)
                ],
                key_sem.at[buffer],
                tile_id * PREFILL_PAGES_PER_TILE + start,
                last_page_ref[0, 0],
                PAGE_MASK_BITS,
                True,
            )
            key_state[buffer, word + 1] = mask
            count += copied
        key_state[buffer, 0] = count

    @pl.when(tile == 0)
    def _():
        start_keys(0, 0)

    count = key_state[slot, 0]
    masks = [key_state[slot, word + 1] for word in range(PREFILL_MASK_WORDS)]

    @pl.when(tile + 1 < tile_count)
    def _():
        start_keys(tile + 1, 1 - slot)

    def page_maxima(rows):
        with jax.named_scope("score_query_columns"):
            logits = lax.dot_general(
                keys_ref[slot],
                q_ref[rows],
                NT_DIM_NUMBERS,
                preferred_element_type=jnp.float32,
            )
            return logits.reshape(PREFILL_PAGES_PER_TILE, PAGE_SIZE, -1).max(1)

    def mask_scores(maxima, positions):
        return jnp.concatenate(
            [
                _mask_page_scores(
                    maxima[start : start + PAGE_MASK_BITS],
                    positions,
                    tile * PREFILL_PAGES_PER_TILE + start,
                    mask,
                    page_axis=0,
                )
                for start, mask in zip(
                    range(0, PREFILL_PAGES_PER_TILE, PAGE_MASK_BITS), masks
                )
            ],
            axis=0,
        )

    def store(rows, maxima):
        scores_ref[tile, :, rows] = mask_scores(maxima, positions_ref[rows].T)

    def store_invalid(rows, maxima):
        scores_ref[tile, :, rows] = maxima

    def invalid_scores(rows):
        return jnp.full(
            (PREFILL_PAGES_PER_TILE, rows.size), -jnp.inf, jnp.float32
        )

    def page_maxima_waited(rows):
        _wait_for_pages(keys_ref.at[slot], key_sem.at[slot], count)
        return page_maxima(rows)

    @pl.when(tile < tile_count - 1)
    def _():
        all_rows = pl.ds(0, query_rows)
        scores_ref[tile] = lax.cond(
            count > 0,
            lambda: mask_scores(
                page_maxima_waited(all_rows), positions_ref[...].T
            ),
            lambda: invalid_scores(all_rows),
        )

    @pl.when(tile == tile_count - 1)
    def _():
        @pl.when(count > 0)
        def _():
            _wait_for_pages(keys_ref.at[slot], key_sem.at[slot], count)
            _select_final_tile(
                page_maxima,
                store,
                scores_ref,
                ids_out_ref,
                chunk_rows,
                k,
                interleave=interleave,
            )

        @pl.when(count == 0)
        def _():
            _select_final_tile(
                invalid_scores,
                store_invalid,
                scores_ref,
                ids_out_ref,
                chunk_rows,
                k,
                interleave=False,
            )


def fused_select(
    index_q,
    keys,
    positions,
    block_table,
    *,
    k=16,
    interpret=None,
    interleave=True,
):
    """Select ordered page IDs with one fused v6e prefill call."""
    if interpret is None:
        interpret = jax.default_backend() != "tpu"
    batch, tokens, groups, index_dim = index_q.shape
    pages = block_table.shape[1]
    if (
        k != 16
        or pages > 1024
        or not use_v6e_prefill_indexer(index_q, pages, interpret=interpret)
    ):
        return select_msa_blocks(
            index_q, keys, positions, block_table, top_k=k, interpret=interpret
        )
    rows = tokens * groups
    query_rows = min(PREFILL_QUERY_ROWS, pl.next_power_of_2(rows))
    query_tiles = pl.cdiv(rows, query_rows)
    padded_rows = query_tiles * query_rows
    page_tiles = pl.cdiv(pages, PREFILL_PAGES_PER_TILE)
    padded_pages = page_tiles * PREFILL_PAGES_PER_TILE
    q = jnp.pad(
        index_q.reshape(batch, rows, index_dim),
        ((0, 0), (0, padded_rows - rows), (0, 0)),
    )
    positions = jnp.where(
        (positions >= 0) & (positions // PAGE_SIZE < pages), positions, -1
    )
    positions = jnp.pad(
        jnp.repeat(positions, groups, axis=1),
        ((0, 0), (0, padded_rows - rows)),
        constant_values=-1,
    )
    last_pages = positions.reshape(batch, query_tiles, query_rows).max(-1)
    last_pages = (last_pages // PAGE_SIZE)[..., None, None]
    table = jnp.pad(
        block_table, ((0, 0), (0, padded_pages - pages)), constant_values=-1
    )
    table = table.reshape(batch, page_tiles, 1, PREFILL_PAGES_PER_TILE)
    result = pl.pallas_call(
        functools.partial(
            _kernel,
            k=k,
            chunk_rows=min(query_rows, 128),
            interleave=interleave,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(batch, query_tiles, page_tiles),
            in_specs=(
                pl.BlockSpec(
                    (None, query_rows, index_dim), lambda b, q, _: (b, q, 0)
                ),
                pl.BlockSpec((None, query_rows, 1), lambda b, q, _: (b, q, 0)),
                pl.BlockSpec(
                    (None, None, 1, 1),
                    lambda b, q, _: (b, q, 0, 0),
                    memory_space=pltpu.SMEM,
                ),
                pl.BlockSpec(
                    (None, page_tiles, 1, PREFILL_PAGES_PER_TILE),
                    lambda b, *_: (b, 0, 0, 0),
                    memory_space=pltpu.SMEM,
                ),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ),
            out_specs=pl.BlockSpec(
                (None, k, query_rows), lambda b, q, _: (b, 0, q)
            ),
            scratch_shapes=(
                pltpu.VMEM(
                    (2, PREFILL_PAGES_PER_TILE * PAGE_SIZE, index_dim),
                    keys.dtype,
                ),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SMEM((2, PREFILL_MASK_WORDS + 1), jnp.int32),
                pltpu.VMEM(
                    (page_tiles, PREFILL_PAGES_PER_TILE, query_rows),
                    jnp.float32,
                ),
            ),
        ),
        out_shape=jax.ShapeDtypeStruct((batch, k, padded_rows), jnp.int32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")
        ),
        name=(
            "msa_indexer_global_overlap"
            if interleave
            else "msa_indexer_global_serial"
        ),
    )(q, positions[..., None], last_pages, table, keys)
    return result[:, :, :rows].swapaxes(1, 2).reshape(batch, tokens, groups, k)
