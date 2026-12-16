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

"""Tiled JAX scoring and top-k selection for MiniMax Sparse Attention."""

import jax.numpy as jnp
from jax import lax

from flywheel_tpu.sparse_attention.msa.common import PAGE_SIZE

INDEX_QUERY_TILE = 16


def msa_indexer(index_q, index_k_cache, query_positions, block_table, top_k):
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
