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

"""Write main and index projections to the same MSA cache slots."""

import jax
import jax.numpy as jnp

from flywheel_tpu.sparse_attention.msa.common import (
    PAGE_SIZE,
    check_kv_caches,
    check_positions_and_table,
)


@jax.jit
def msa_cache_write(
    new_k: jax.Array,
    new_v: jax.Array,
    new_index_k: jax.Array,
    k_cache: jax.Array,
    v_cache: jax.Array,
    index_k_cache: jax.Array,
    query_positions: jax.Array,
    block_table: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return the three caches with new rows written at query_positions.

    New K/V projections are [B, T, KV heads, head dim]. The shared index
    projection is [B, T, index dim]. The caches use the flash_msa layout
    and share physical page IDs. Live writes must map to distinct allocated
    physical slots. Padded positions (-1) are ignored.
    """
    check_kv_caches(k_cache, v_cache)
    if new_k.ndim != 4 or new_v.shape != new_k.shape:
        raise ValueError("Expected matching rank-four new K/V projections.")
    batch, tokens, groups, head_dim = new_k.shape
    check_positions_and_table(query_positions, block_table, batch)
    if query_positions.shape[1] != tokens or (groups, head_dim) != (
        k_cache.shape[1],
        k_cache.shape[-1],
    ):
        raise ValueError(
            "New K/V must match the positions and the K/V cache geometry."
        )
    if (
        new_index_k.ndim != 3
        or new_index_k.shape[:2] != (batch, tokens)
        or not new_index_k.shape[-1]
        or index_k_cache.shape
        != (k_cache.shape[0], PAGE_SIZE, new_index_k.shape[-1])
    ):
        raise ValueError("Expected one shared index key per cache token.")
    if any(
        array.dtype != jnp.bfloat16
        for array in (new_k, new_v, new_index_k, index_k_cache)
    ):
        raise TypeError("Cache writes and index cache must use bfloat16.")

    logical = query_positions // PAGE_SIZE
    physical = block_table[
        jnp.arange(batch)[:, None],
        jnp.clip(logical, 0, block_table.shape[1] - 1),
    ]
    valid = (
        (logical >= 0)
        & (logical < block_table.shape[1])
        & (physical >= 0)
        & (physical < k_cache.shape[0])
    )
    # Scatter drops the out-of-bounds sentinel. Every valid row remains unique.
    page = jnp.where(valid, physical, k_cache.shape[0])
    offset = query_positions % PAGE_SIZE
    return (
        k_cache.at[page, :, offset, :].set(new_k, mode="drop"),
        v_cache.at[page, :, offset, :].set(new_v, mode="drop"),
        index_k_cache.at[page, offset, :].set(new_index_k, mode="drop"),
    )
