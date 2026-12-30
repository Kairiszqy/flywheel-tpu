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

"""Convert MSA logical block selections to DMA page IDs and causal lengths."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.core.tpu import NUM_LANES, NUM_SUBLANES
from flywheel_tpu.sparse_attention.msa.common import PAGE_SIZE
from flywheel_tpu.sparse_attention.msa.indexer import select_msa_blocks

_SCHEDULE_TILE_SIZE = NUM_LANES * NUM_SUBLANES


def _schedule_kernel(
    table_ref, logical_ref, position_ref, page_ref, length_ref
):
    shape = (NUM_SUBLANES, NUM_LANES)
    logical = logical_ref[...].reshape(shape)
    position = position_ref[...].reshape(shape)
    safe = jnp.maximum(logical, 0)
    lane = safe % NUM_LANES
    segment = safe // NUM_LANES
    pages = jnp.full(shape, -1, jnp.int32)
    for i in range(table_ref.shape[0]):
        # A dynamic gather can read one lane tile at a time on v6e.
        entries = jnp.broadcast_to(table_ref[i], shape)
        values = jnp.take_along_axis(
            entries, lane, axis=1, mode="promise_in_bounds"
        )
        pages = jnp.where(segment == i, values, pages)
    page_ref[...] = pages.reshape(-1)
    lengths = jnp.clip(position + 1 - logical * PAGE_SIZE, 0, PAGE_SIZE)
    length_ref[...] = jnp.where(logical >= 0, lengths, 0).reshape(-1)


def _vector_schedule(logical, query_positions, block_table):
    _, tokens, groups, top_k = logical.shape
    pages = block_table.shape[1]
    entries = logical.size
    width = _SCHEDULE_TILE_SIZE
    padding = -entries % width
    logical_ids = jnp.pad(logical.reshape(-1), (0, padding), constant_values=-1)
    positions = jnp.broadcast_to(
        query_positions[:, :, None, None], logical.shape
    ).reshape(-1)
    positions = jnp.pad(positions, (0, padding))
    table = jnp.pad(
        block_table[0], (0, -pages % NUM_LANES), constant_values=-1
    ).reshape(-1, NUM_LANES)
    spec = pl.BlockSpec((width,), lambda i: (i,))
    physical, lengths = pl.pallas_call(
        _schedule_kernel,
        grid=(logical_ids.size // width,),
        in_specs=(pl.BlockSpec(table.shape, lambda _: (0, 0)), spec, spec),
        out_specs=(spec, spec),
        out_shape=(jax.ShapeDtypeStruct(logical_ids.shape, jnp.int32),) * 2,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        name="msa_page_translate",
    )(table, logical_ids, positions)
    return jnp.stack((physical[:entries], lengths[:entries]), axis=-1).reshape(
        tokens, groups, top_k, 2
    )


def msa_schedule_from_selection(
    logical, query_positions, block_table, *, interpret=None
):
    """Convert selected logical pages to physical pages and valid lengths."""
    batch, tokens, groups, _ = logical.shape
    if (
        not interpret
        and batch == 1
        and tokens >= 32
        and block_table.shape[1] <= 1024
        and jax.default_backend() == "tpu"
        and pltpu.get_tpu_info().generation == 6
    ):
        return _vector_schedule(logical, query_positions, block_table)

    physical = block_table[
        jnp.arange(batch)[:, None, None, None], jnp.maximum(logical, 0)
    ]
    lengths = jnp.clip(
        query_positions[:, :, None, None] + 1 - logical * PAGE_SIZE,
        0,
        PAGE_SIZE,
    )
    lengths = jnp.where(logical >= 0, lengths, 0)
    return jnp.stack((physical, lengths), axis=-1).reshape(
        batch * tokens, groups, logical.shape[-1], 2
    )


def msa_page_schedule(
    index_q,
    index_k_cache,
    query_positions,
    block_table,
    top_k,
    *,
    interpret=None,
):
    """Return physical pages and lengths as [tokens, KV heads, top_k, 2]."""
    logical = select_msa_blocks(
        index_q,
        index_k_cache,
        query_positions,
        block_table,
        top_k=top_k,
        interpret=interpret,
    )
    return msa_schedule_from_selection(
        logical, query_positions, block_table, interpret=interpret
    )
