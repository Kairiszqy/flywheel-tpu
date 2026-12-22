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

"""RPA v3-style paged attention over MSA's per-query page selections.

Each work item is one query token and KV head group. Gather several selected
pages into VMEM and prefetch the next tile, including across work items.
The separate K/V cache arrays are read directly by DMA.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.core.tpu import BF16_TILE_ROWS, NUM_LANES, NUM_SUBLANES
from flywheel_tpu.softmax_attention.config import LOG2E, NT_DIM_NUMBERS
from flywheel_tpu.softmax_attention.kernels.decode import lane_broadcast
from flywheel_tpu.sparse_attention.msa.common import PAGE_SIZE

MASKED_SCORE = -1e30
MAX_PAGES_PER_TILE = 16
WORK_PER_PROGRAM = 16


def _attention_kernel(
    q_ref,
    k_hbm,
    v_hbm,
    schedule_ref,
    output_ref,
    k_tiles,
    v_tiles,
    k_sems,
    v_sems,
    *,
    groups: int,
    pages_per_tile: int,
    num_tiles: int,
    scale: float,
):
    work_count, rows, head_dim = q_ref.shape
    offsets = jnp.arange(PAGE_SIZE, dtype=jnp.int32)[None, :]

    def start_tile(work, tile, buffer):
        group = (pl.program_id(0) * work_count + work) % groups

        def copy_page(slot, page, live):
            @pl.when(live)
            def _():
                span = pl.ds(slot * PAGE_SIZE, PAGE_SIZE)
                pltpu.make_async_copy(
                    k_hbm.at[page, group],
                    k_tiles.at[buffer, span],
                    k_sems.at[buffer],
                ).start()
                pltpu.make_async_copy(
                    v_hbm.at[page, group],
                    v_tiles.at[buffer, span],
                    v_sems.at[buffer],
                ).start()

        num_pages = jnp.int32(0)
        for slot in range(pages_per_tile):
            entry = 2 * (tile * pages_per_tile + slot)
            live = schedule_ref[work, entry + 1] > 0
            copy_page(slot, schedule_ref[work, entry], live)
            num_pages += live.astype(jnp.int32)
        return num_pages

    def accumulate(query, work, tile, buffer, state):
        row_max, row_sum, acc = state
        k, v = k_tiles[buffer], v_tiles[buffer]
        mask = jnp.concatenate(
            [
                offsets
                < schedule_ref[work, 2 * (tile * pages_per_tile + i) + 1]
                for i in range(pages_per_tile)
            ],
            axis=1,
        )
        scores = lax.dot_general(
            query, k, NT_DIM_NUMBERS, preferred_element_type=jnp.float32
        )
        scores = jnp.where(mask, scores * scale, MASKED_SCORE)
        next_max = jnp.maximum(
            row_max, lane_broadcast(scores.max(-1, keepdims=True), NUM_LANES)
        )
        weights = jnp.where(
            mask,
            jnp.exp2(scores - lane_broadcast(next_max, scores.shape[-1])),
            0,
        )
        alpha = jnp.exp2(row_max - next_max)
        row_sum = row_sum * alpha + lane_broadcast(
            weights.sum(-1, keepdims=True), NUM_LANES
        )
        values = jnp.where(lane_broadcast(mask.T, head_dim), v, 0)
        pv = jnp.dot(
            weights.astype(v.dtype), values, preferred_element_type=jnp.float32
        )
        return next_max, row_sum, acc * lane_broadcast(alpha, head_dim) + pv

    first_pages = start_tile(0, 0, 0)

    def attend_work(work, num_pages):
        query = q_ref[work]

        def attend_tile(tile, carry):
            num_pages, row_max, row_sum, acc = carry
            step = work * num_tiles + tile
            buffer = step % 2
            next_step = step + 1
            next_pages = lax.cond(
                next_step < work_count * num_tiles,
                lambda: start_tile(
                    next_step // num_tiles, next_step % num_tiles, 1 - buffer
                ),
                lambda: jnp.int32(0),
            )

            def compute():
                # Each page signals the same semaphore. Wait for the total
                # transfer size, even if some of the slots were skipped.
                span = pl.ds(0, num_pages * PAGE_SIZE)
                k_wait = k_tiles.at[buffer, span]
                v_wait = v_tiles.at[buffer, span]
                pltpu.make_async_copy(k_wait, k_wait, k_sems.at[buffer]).wait()
                pltpu.make_async_copy(v_wait, v_wait, v_sems.at[buffer]).wait()
                return accumulate(
                    query, work, tile, buffer, (row_max, row_sum, acc)
                )

            row_max, row_sum, acc = lax.cond(
                num_pages > 0, compute, lambda: (row_max, row_sum, acc)
            )
            return next_pages, row_max, row_sum, acc

        num_pages, _, row_sum, acc = lax.fori_loop(
            0,
            num_tiles,
            attend_tile,
            (
                num_pages,
                jnp.full((rows, NUM_LANES), MASKED_SCORE, jnp.float32),
                jnp.zeros((rows, NUM_LANES), jnp.float32),
                jnp.zeros((rows, head_dim), jnp.float32),
            ),
            unroll=num_tiles == 1,
        )
        denom = jnp.where(row_sum > 0, row_sum, 1)
        output_ref[work] = (acc / lane_broadcast(denom, head_dim)).astype(
            output_ref.dtype
        )
        return num_pages

    lax.fori_loop(0, work_count, attend_work, first_pages)


def msa_attention_pallas(q, k_cache, v_cache, schedule, *, sm_scale, interpret):
    """Attend grouped queries with an RPA-style KV pipeline and paged caches."""
    tokens, groups, group_size, head_dim = q.shape
    top_k = schedule.shape[-2]
    pages_per_tile = min(MAX_PAGES_PER_TILE, pl.next_power_of_2(top_k))
    num_tiles = pl.cdiv(top_k, pages_per_tile)
    schedule_width = (
        pl.cdiv(2 * num_tiles * pages_per_tile, NUM_SUBLANES) * NUM_SUBLANES
    )
    total_work = tokens * groups
    work_count = min(total_work, WORK_PER_PROGRAM)
    padding = -total_work % work_count

    rows = pl.cdiv(group_size, BF16_TILE_ROWS) * BF16_TILE_ROWS
    q = jnp.pad(
        q.reshape(total_work, group_size, head_dim),
        ((0, padding), (0, rows - group_size), (0, 0)),
    )
    schedule = jnp.pad(
        schedule.reshape(total_work, 2 * top_k),
        ((0, padding), (0, schedule_width - 2 * top_k)),
    ).reshape(-1, work_count, schedule_width)

    q_spec = pl.BlockSpec((work_count, rows, head_dim), lambda i: (i, 0, 0))
    schedule_spec = pl.BlockSpec(
        (None, work_count, schedule_width),
        lambda i: (i, 0, 0),
        memory_space=pltpu.SMEM,
    )
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    tile = pltpu.VMEM((2, pages_per_tile * PAGE_SIZE, head_dim), q.dtype)
    sem = pltpu.SemaphoreType.DMA((2,))
    result = pl.pallas_call(
        functools.partial(
            _attention_kernel,
            groups=groups,
            pages_per_tile=pages_per_tile,
            num_tiles=num_tiles,
            scale=sm_scale * LOG2E,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(pl.cdiv(total_work, work_count),),
            in_specs=(q_spec, hbm, hbm, schedule_spec),
            out_specs=q_spec,
            scratch_shapes=(tile, tile, sem, sem),
        ),
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="msa_rpa_attention",
    )(q, k_cache, v_cache, schedule)
    return result[:total_work, :group_size].reshape(
        tokens, groups, group_size, head_dim
    )
