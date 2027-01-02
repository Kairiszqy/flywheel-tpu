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

Each work item is one query token and KV head group. Gather selected pages
from the separate K/V cache arrays into VMEM and prefetch ahead across work
items. The v6e prefill schedule processes two independent work items at once.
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
V6E_WORK_PER_PROGRAM = 64
V6E_PREFETCH_DEPTH = 3
V6E_PREFILL_PAIR_SIZE = 2
V6E_DECODE_ROWS = 32
V6E_RESIDENT_PAGES = 32
V6E_RESIDENT_QUERY_BLOCK = 16
V6E_RESIDENT_BLOCKS_PER_PROGRAM = 4


def _start_tile(
    k_hbm,
    v_hbm,
    schedule_ref,
    k_tiles,
    v_tiles,
    k_sems,
    v_sems,
    buffer,
    work,
    tile,
    group,
    pages_per_tile,
    value_offset=0,
):
    """Start copying the live pages and count the transfers for each cache."""

    def copy_page(slot, page, live):
        @pl.when(live)
        def _():
            start = slot * PAGE_SIZE
            pltpu.make_async_copy(
                k_hbm.at[page, group],
                k_tiles.at[buffer, pl.ds(start, PAGE_SIZE)],
                k_sems.at[buffer],
            ).start()
            pltpu.make_async_copy(
                v_hbm.at[page, group],
                v_tiles.at[buffer, pl.ds(value_offset + start, PAGE_SIZE)],
                v_sems.at[buffer],
            ).start()

    num_pages = jnp.int32(0)
    for slot in range(pages_per_tile):
        entry = 2 * (tile * pages_per_tile + slot)
        live = schedule_ref[work, entry + 1] > 0
        copy_page(slot, schedule_ref[work, entry], live)
        num_pages += live.astype(jnp.int32)
    return num_pages


def _wait_for_tile(ref, sem, buffer, rows):
    # A semaphore counts all bytes copied, including when slots have holes.
    span = ref.at[buffer, pl.ds(0, rows)]
    pltpu.make_async_copy(span, span, sem.at[buffer]).wait()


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
    prefetch_depth: int,
    scale: float,
):
    work_count, rows, head_dim = q_ref.shape
    buffers = prefetch_depth + 1
    steps = work_count * num_tiles
    offsets = jnp.arange(PAGE_SIZE, dtype=jnp.int32)[None, :]

    def start_tile(work, tile, buffer):
        group = (pl.program_id(0) * work_count + work) % groups

        return _start_tile(
            k_hbm,
            v_hbm,
            schedule_ref,
            k_tiles,
            v_tiles,
            k_sems,
            v_sems,
            buffer,
            work,
            tile,
            group,
            pages_per_tile,
        )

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

    # Keep one slot for the current tile while the other slots are in flight.
    # The counts are in processing order, independent of the VMEM slot.
    first_counts = tuple(
        start_tile(step // num_tiles, step % num_tiles, step)
        if step < steps
        else jnp.int32(0)
        for step in range(prefetch_depth)
    )

    def attend_work(work, counts):
        query = q_ref[work]

        def attend_tile(tile, carry):
            counts, row_max, row_sum, acc = carry
            num_pages = counts[0]
            step = work * num_tiles + tile
            buffer = step % buffers
            next_step = step + prefetch_depth
            next_pages = lax.cond(
                next_step < steps,
                lambda: start_tile(
                    next_step // num_tiles,
                    next_step % num_tiles,
                    next_step % buffers,
                ),
                lambda: jnp.int32(0),
            )

            def compute():
                _wait_for_tile(k_tiles, k_sems, buffer, num_pages * PAGE_SIZE)
                _wait_for_tile(v_tiles, v_sems, buffer, num_pages * PAGE_SIZE)
                return accumulate(
                    query, work, tile, buffer, (row_max, row_sum, acc)
                )

            row_max, row_sum, acc = lax.cond(
                num_pages > 0, compute, lambda: (row_max, row_sum, acc)
            )
            return (*counts[1:], next_pages), row_max, row_sum, acc

        counts, _, row_sum, acc = lax.fori_loop(
            0,
            num_tiles,
            attend_tile,
            (
                counts,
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
        return counts

    lax.fori_loop(0, work_count, attend_work, first_counts)


def _v6e_attention_kernel(
    q_ref,
    k_hbm,
    v_hbm,
    schedule_ref,
    output_ref,
    kv_tiles,
    dma,
    *,
    groups,
    work_batch,
    pages_per_tile,
    scale,
):
    """Prefetch single-tile work and group independent QK and PV products."""
    work_count, rows, head_dim = q_ref.shape
    batches = work_count // work_batch
    ahead = min(V6E_PREFETCH_DEPTH, batches)
    ring = min(ahead + 1, batches)
    tile_rows = pages_per_tile * PAGE_SIZE
    offsets = jnp.arange(PAGE_SIZE, dtype=jnp.int32)[None, :]
    value_offsets = jnp.arange(PAGE_SIZE, dtype=jnp.int32)[:, None]

    def gather(batch):
        # A slot stores K then V in VMEM. One semaphore accounts for both
        # transfers while the persistent caches keep their separate layouts.
        first_slot = work_batch * (batch % ring)
        counts = []
        for i in range(work_batch):
            work = batch * work_batch + i
            group = (pl.program_id(0) * work_count + work) % groups
            slot = first_slot + i
            counts.append(
                _start_tile(
                    k_hbm,
                    v_hbm,
                    schedule_ref,
                    kv_tiles,
                    kv_tiles,
                    dma,
                    dma,
                    slot,
                    work,
                    0,
                    group,
                    pages_per_tile,
                    value_offset=tile_rows,
                )
            )
        return tuple(counts)

    def wait(slot, count):
        @pl.when(count > 0)
        def _():
            _wait_for_tile(kv_tiles, dma, slot, 2 * count * PAGE_SIZE)

    def softmax(logits, lengths):
        live = jnp.concatenate([offsets < length for length in lengths], axis=1)
        scores = jnp.where(live, logits * scale, MASKED_SCORE)
        row_max = jnp.maximum(scores.max(-1, keepdims=True), MASKED_SCORE)
        weights = jnp.where(
            live, jnp.exp2(scores - lane_broadcast(row_max, tile_rows)), 0
        )
        return weights.astype(kv_tiles.dtype), weights.sum(-1, keepdims=True)

    def query(work):
        q = q_ref[work]
        if work_batch == 1:
            # Pad inside the call so decode needs no separate pad and slice
            # kernels around the attention launch.
            q = jnp.pad(q, ((0, V6E_DECODE_ROWS - rows), (0, 0)))
        return q

    def attend(batch, staging):
        first_work = batch * work_batch
        first_slot = (batch % ring) * work_batch
        next_batch = batch + ahead
        new_counts = lax.cond(
            next_batch < batches,
            lambda: gather(next_batch),
            lambda: (jnp.int32(0),) * work_batch,
        )
        counts = staging[0]
        for i, count in enumerate(counts):
            wait(first_slot + i, count)

        active = sum(counts) > 0

        @pl.when(active)
        def _():
            lengths = [
                tuple(
                    schedule_ref[first_work + i, 2 * j + 1]
                    for j in range(pages_per_tile)
                )
                for i in range(work_batch)
            ]
            values = [
                jnp.where(
                    jnp.concatenate(
                        [value_offsets < size for size in lens], axis=0
                    ),
                    kv_tiles[first_slot + i, pl.ds(tile_rows, tile_rows)],
                    0,
                )
                for i, lens in enumerate(lengths)
            ]
            logits = [
                lax.dot_general(
                    query(first_work + i),
                    kv_tiles[first_slot + i, pl.ds(0, tile_rows)],
                    NT_DIM_NUMBERS,
                    preferred_element_type=jnp.float32,
                )
                for i in range(work_batch)
            ]
            weights, sums = zip(*(
                softmax(scores, lens) for scores, lens in zip(logits, lengths)
            ))
            products = [
                jnp.dot(w, v, preferred_element_type=jnp.float32)
                for w, v in zip(weights, values)
            ]
            for i, (pv, row_sum) in enumerate(zip(products, sums)):
                denom = lane_broadcast(
                    jnp.where(row_sum > 0, row_sum, 1), head_dim
                )
                output_ref[first_work + i] = (pv[:rows] / denom[:rows]).astype(
                    output_ref.dtype
                )

        @pl.when(~active)
        def _():
            output_ref[pl.ds(first_work, work_batch)] = jnp.zeros(
                (work_batch, rows, head_dim), output_ref.dtype
            )

        return (*staging[1:], new_counts)

    lax.fori_loop(0, batches, attend, tuple(gather(i) for i in range(ahead)))


def _resident_attention_kernel(
    q_ref,
    k_hbm,
    v_hbm,
    lengths_ref,
    output_ref,
    k_ref,
    v_ref,
    k_sem,
    v_sem,
    *,
    query_block,
    heads,
    scale,
):
    """Read one KV group's small cache once for a block of query tiles."""
    work, rows, head_dim = q_ref.shape
    pages = k_ref.shape[0]
    group = pl.program_id(1)
    pltpu.make_async_copy(k_hbm.at[:, group], k_ref, k_sem).start()
    pltpu.make_async_copy(v_hbm.at[:, group], v_ref, v_sem).start()
    pltpu.make_async_copy(k_ref, k_ref, k_sem).wait()
    pltpu.make_async_copy(v_ref, v_ref, v_sem).wait()
    keys = k_ref[...].reshape(-1, head_dim)
    values = v_ref[...].reshape(-1, head_dim)
    offsets = jnp.tile(jnp.arange(PAGE_SIZE, dtype=jnp.int32), pages)

    def attend(i, _):
        lengths = lengths_ref[i]
        # Every head in the group shares the selected pages for its query.
        limits = jnp.broadcast_to(
            lengths[:, None, :, None], (query_block, heads, pages, PAGE_SIZE)
        ).reshape(rows, -1)
        mask = limits > offsets[None, :]
        scores = lax.dot_general(
            q_ref[i], keys, NT_DIM_NUMBERS, preferred_element_type=jnp.float32
        )
        scores = jnp.where(mask, scores * scale, MASKED_SCORE)
        row_max = jnp.maximum(scores.max(-1, keepdims=True), MASKED_SCORE)
        weights = jnp.where(
            mask,
            jnp.exp2(scores - lane_broadcast(row_max, scores.shape[-1])),
            0,
        )
        # A value can be kept if any query in the tile sees it. Other
        # queries still give it zero weight. Mask unused values before PV
        # because unfilled cache slots can be nonfinite.
        value_limits = jnp.broadcast_to(
            lengths.max(0)[:, None], (pages, PAGE_SIZE)
        ).reshape(-1, 1)
        live = value_limits > offsets[:, None]
        masked_values = jnp.where(lane_broadcast(live, head_dim), values, 0)
        acc = jnp.dot(
            weights.astype(values.dtype),
            masked_values,
            preferred_element_type=jnp.float32,
        )
        row_sum = weights.sum(-1, keepdims=True)
        denom = lane_broadcast(jnp.where(row_sum > 0, row_sum, 1), head_dim)
        output_ref[i] = (acc / denom).astype(output_ref.dtype)

    lax.fori_loop(0, work, attend, None)


def _resident_attention(q, k_cache, v_cache, lengths, *, sm_scale):
    tokens, groups, heads, head_dim = q.shape
    pages = k_cache.shape[0]
    block = V6E_RESIDENT_QUERY_BLOCK
    blocks = pl.cdiv(tokens, block)
    work = min(blocks, V6E_RESIDENT_BLOCKS_PER_PROGRAM)
    programs = pl.cdiv(blocks, work)
    padded = programs * work * block
    q = jnp.pad(q, ((0, padded - tokens), (0, 0), (0, 0), (0, 0)))
    q = q.reshape(-1, block, groups, heads, head_dim).transpose(0, 2, 1, 3, 4)
    q = q.reshape(-1, groups, block * heads, head_dim)
    lengths = jnp.pad(lengths, ((0, padded - tokens), (0, 0), (0, 0)))
    lengths = lengths.reshape(-1, block, groups, pages).transpose(0, 2, 1, 3)

    q_spec = pl.BlockSpec(
        (work, None, block * heads, head_dim), lambda i, g: (i, g, 0, 0)
    )
    length_spec = pl.BlockSpec(
        (work, None, block, pages), lambda i, g: (i, g, 0, 0)
    )
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    cache = pltpu.VMEM((pages, PAGE_SIZE, head_dim), q.dtype)
    sem = pltpu.SemaphoreType.DMA
    result = pl.pallas_call(
        functools.partial(
            _resident_attention_kernel,
            query_block=block,
            heads=heads,
            scale=sm_scale * LOG2E,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(programs, groups),
            in_specs=(q_spec, hbm, hbm, length_spec),
            out_specs=q_spec,
            scratch_shapes=(cache, cache, sem, sem),
        ),
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel")
        ),
        name="msa_rpa_attention_resident",
    )(q, k_cache, v_cache, lengths)
    result = result.reshape(-1, groups, block, heads, head_dim)
    return result.transpose(0, 2, 1, 3, 4).reshape(
        padded, groups, heads, head_dim
    )[:tokens]


def _paged_attention(
    q, k_cache, v_cache, schedule, *, sm_scale, interpret, tuned
):
    tokens, groups, group_size, head_dim = q.shape
    top_k = schedule.shape[-2]
    pages_per_tile = min(MAX_PAGES_PER_TILE, pl.next_power_of_2(top_k))
    num_tiles = pl.cdiv(top_k, pages_per_tile)
    schedule_width = (
        pl.cdiv(2 * num_tiles * pages_per_tile, NUM_SUBLANES) * NUM_SUBLANES
    )
    total_work = tokens * groups
    work_count = min(
        total_work, V6E_WORK_PER_PROGRAM if tuned else WORK_PER_PROGRAM
    )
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
    if tuned:
        work_batch = 1 if tokens == 1 else V6E_PREFILL_PAIR_SIZE
        batches = work_count // work_batch
        buffers = work_batch * min(V6E_PREFETCH_DEPTH + 1, batches)
        tile = pltpu.VMEM(
            (buffers, 2 * pages_per_tile * PAGE_SIZE, head_dim), q.dtype
        )
        scratch = (tile, pltpu.SemaphoreType.DMA((buffers,)))
        kernel = functools.partial(
            _v6e_attention_kernel,
            groups=groups,
            work_batch=work_batch,
            pages_per_tile=pages_per_tile,
            scale=sm_scale * LOG2E,
        )
    else:
        tile = pltpu.VMEM((2, pages_per_tile * PAGE_SIZE, head_dim), q.dtype)
        sem = pltpu.SemaphoreType.DMA((2,))
        scratch = (tile, tile, sem, sem)
        kernel = functools.partial(
            _attention_kernel,
            groups=groups,
            pages_per_tile=pages_per_tile,
            num_tiles=num_tiles,
            prefetch_depth=1,
            scale=sm_scale * LOG2E,
        )
    result = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(pl.cdiv(total_work, work_count),),
            in_specs=(q_spec, hbm, hbm, schedule_spec),
            out_specs=q_spec,
            scratch_shapes=scratch,
        ),
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="msa_rpa_attention",
    )(q, k_cache, v_cache, schedule)
    return result[:total_work, :group_size].reshape(
        tokens, groups, group_size, head_dim
    )


def msa_attention_pallas(q, k_cache, v_cache, schedule, *, sm_scale, interpret):
    """Attend grouped queries using physical page IDs and causal lengths."""
    tuned = (
        not interpret
        and schedule.shape[-2] == MAX_PAGES_PER_TILE
        and q.shape[1:] == (4, 16, 128)
        and pltpu.get_tpu_info().generation == 6
    )
    if tuned:
        # Keep the cache in HBM when attention is compiled alongside routing.
        # A whole-cache VMEM copy can compete with the paged DMA pipeline.
        k_cache = pltpu.with_memory_space_constraint(k_cache, pltpu.HBM)
        v_cache = pltpu.with_memory_space_constraint(v_cache, pltpu.HBM)

    def paged():
        return _paged_attention(
            q,
            k_cache,
            v_cache,
            schedule,
            sm_scale=sm_scale,
            interpret=interpret,
            tuned=tuned,
        )

    if tuned and q.shape[0] >= 32 and k_cache.shape[0] == V6E_RESIDENT_PAGES:
        physical, length = schedule[..., 0], schedule[..., 1]
        matches = physical[..., None] == jnp.arange(
            V6E_RESIDENT_PAGES, dtype=jnp.int32
        )
        lengths = jnp.where(matches, length[..., None], 0).max(-2)
        # Dense masks describe one copy per page. Repeated live physical
        # pages must contribute once per selection, so use paged attention.
        unique = jnp.all((lengths > 0).sum(-1) == (length > 0).sum(-1))
        return lax.cond(
            unique,
            lambda: _resident_attention(
                q, k_cache, v_cache, lengths, sm_scale=sm_scale
            ),
            paged,
        )
    return paged()
