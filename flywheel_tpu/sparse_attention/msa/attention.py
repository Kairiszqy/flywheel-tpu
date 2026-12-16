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

"""Paged forward for the original MiniMax Sparse Attention architecture."""

import functools
import math

import jax
import jax.numpy as jnp
from jax import lax

from flywheel_tpu.core.tpu import NUM_SUBLANES
from flywheel_tpu.sparse_attention.msa.kernels.attention import (
    PAGE_SIZE,
    msa_attention_pallas,
)

INDEX_QUERY_TILE = 16


def _select_blocks(index_q, index_k_cache, query_positions, block_table, top_k):
    """Return logical page IDs by causal max score, forcing the local page."""
    _, num_queries, num_groups, index_dim = index_q.shape
    num_pages = block_table.shape[1]
    tile = min(INDEX_QUERY_TILE, num_queries)
    padding = -num_queries % tile
    page_offsets = jnp.arange(num_pages, dtype=jnp.int32) * PAGE_SIZE
    key_positions = page_offsets[:, None] + jnp.arange(
        PAGE_SIZE, dtype=jnp.int32
    )

    def route_request(operands):
        queries, positions, page_ids = operands
        valid_page = (page_ids >= 0) & (page_ids < index_k_cache.shape[0])
        keys = index_k_cache[jnp.clip(page_ids, 0, index_k_cache.shape[0] - 1)]
        keys = keys.reshape(-1, index_dim)
        queries = jnp.pad(queries, ((0, padding), (0, 0), (0, 0)))
        positions = jnp.pad(positions, (0, padding), constant_values=-1)

        def route_tile(operands):
            query, position = operands
            # The positive index scale is common to every block for a query.
            # It cancels in the top-k ranking.
            scores = jnp.dot(
                query.reshape(tile * num_groups, index_dim),
                keys.T,
                preferred_element_type=jnp.float32,
            ).reshape(tile, num_groups, num_pages, PAGE_SIZE)
            active = (position >= 0) & (position < num_pages * PAGE_SIZE)
            visible = (
                active[:, None, None]
                & valid_page[None, :, None]
                & (key_positions[None] <= position[:, None, None])
            )
            scores = jnp.where(visible[:, None], scores, -jnp.inf).max(axis=-1)
            local = (
                active[:, None]
                & valid_page[None, :]
                & (position[:, None] // PAGE_SIZE == page_offsets // PAGE_SIZE)
            )
            scores = jnp.where(local[:, None, :], jnp.inf, scores)
            best_scores, blocks = lax.top_k(scores, top_k)
            return jnp.where(best_scores > -jnp.inf, blocks, -1)

        routed = lax.map(
            route_tile,
            (
                queries.reshape(-1, tile, num_groups, index_dim),
                positions.reshape(-1, tile),
            ),
        )
        return routed.reshape(-1, num_groups, top_k)[:num_queries]

    return lax.map(route_request, (index_q, query_positions, block_table))


def _check_operands(
    q, k_cache, v_cache, index_q, index_k_cache, positions, table, top_k
):
    if q.ndim != 4 or k_cache.ndim != 4 or k_cache.shape != v_cache.shape:
        raise ValueError(
            "Expected rank-four Q and matching rank-four K/V caches."
        )
    batch, tokens, heads, head_dim = q.shape
    pages, groups, page_size, key_dim = k_cache.shape
    if not all(q.shape) or not all(k_cache.shape) or heads % groups:
        raise ValueError(
            "All dimensions must be positive and KV heads must divide Q heads."
        )
    if (
        head_dim != key_dim
        or page_size != PAGE_SIZE
        or head_dim not in (128, 256)
    ):
        raise ValueError(
            f"Expected {PAGE_SIZE}-token pages and matching head dimensions of"
            " 128 or 256."
        )
    if any(
        x.dtype != jnp.bfloat16
        for x in (q, k_cache, v_cache, index_q, index_k_cache)
    ):
        raise TypeError(
            "Q, K/V caches, and index projections must use bfloat16."
        )
    if (
        index_q.ndim != 4
        or index_q.shape[:3] != (batch, tokens, groups)
        or index_q.shape[-1] == 0
        or index_k_cache.shape != (pages, PAGE_SIZE, index_q.shape[-1])
    ):
        raise ValueError(
            "Expected one index query per KV head and one shared index key per"
            " cache token."
        )
    if (
        positions.shape != (batch, tokens)
        or table.ndim != 2
        or table.shape[0] != batch
    ):
        raise ValueError(
            "Expected query_positions [B, T] and block_table [B,"
            " pages_per_request]."
        )
    if positions.dtype != jnp.int32 or table.dtype != jnp.int32:
        raise TypeError("query_positions and block_table must use int32.")
    if not 1 <= top_k <= table.shape[1]:
        raise ValueError(
            "top_k must be positive and no larger than pages_per_request."
        )


@functools.partial(jax.jit, static_argnames=("top_k", "sm_scale", "interpret"))
def flash_msa(
    q: jax.Array,
    k_cache: jax.Array,
    v_cache: jax.Array,
    index_q: jax.Array,
    index_k_cache: jax.Array,
    query_positions: jax.Array,
    block_table: jax.Array,
    *,
    top_k: int,
    sm_scale: float | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Apply causal MiniMax Sparse Attention to projected queries and caches.

    Args:
      q: [batch, query tokens, query heads, head dimension].
      k_cache: [physical pages, KV heads, 128, head dimension].
      v_cache: Same shape as k_cache. Both caches must already include the
        query chunk's own tokens. Adjacent query heads share a KV head.
      index_q: [batch, query tokens, KV heads, index dimension].
      index_k_cache: [physical pages, 128, index dimension], sharing page
        IDs with the main caches. Index keys are shared across KV heads.
      query_positions: Zero-based cache positions [batch, query tokens].
        Use -1 for padded queries, whose outputs are zero.
      block_table: [batch, pages per request] mapping logical to physical
        pages. Use -1 for unused entries. Each live query's local page must
        exist. Visible Q, K and V entries must be finite.
      top_k: Maximum selected pages per group, including the local page.
      sm_scale: Optional attention scale, defaulting to head dimension**-0.5.
      interpret: Run Pallas in the TPU interpreter for CPU correctness checks.

    Returns:
      A bfloat16 array with the same shape as q.
    """
    _check_operands(
        q,
        k_cache,
        v_cache,
        index_q,
        index_k_cache,
        query_positions,
        block_table,
        top_k,
    )
    if sm_scale is None:
        sm_scale = q.shape[-1] ** -0.5
    if not math.isfinite(sm_scale) or sm_scale <= 0:
        raise ValueError("sm_scale must be finite and positive.")

    logical = _select_blocks(
        index_q, index_k_cache, query_positions, block_table, top_k
    )
    physical = block_table[
        jnp.arange(q.shape[0])[:, None, None, None], jnp.maximum(logical, 0)
    ]
    lengths = jnp.clip(
        query_positions[:, :, None, None] + 1 - logical * PAGE_SIZE,
        0,
        PAGE_SIZE,
    )
    lengths = jnp.where(logical >= 0, lengths, 0)
    batch, tokens, heads, head_dim = q.shape
    groups = k_cache.shape[1]
    schedule = jnp.stack((physical, lengths), axis=-1).reshape(
        batch * tokens, groups, 2 * top_k
    )
    schedule = jnp.pad(
        schedule, ((0, 0), (0, 0), (0, -(2 * top_k) % NUM_SUBLANES))
    )
    out = msa_attention_pallas(
        q.reshape(batch * tokens, groups, heads // groups, head_dim),
        k_cache,
        v_cache,
        schedule,
        top_k=top_k,
        sm_scale=sm_scale,
        interpret=interpret,
    )
    return out.reshape(q.shape)
