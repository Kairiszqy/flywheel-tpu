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

"""Select logical MSA blocks for each query and KV head."""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.core.tpu import BF16_TILE_ROWS, NUM_LANES
from flywheel_tpu.sparse_attention.msa.common import (
    PAGE_SIZE,
    check_positions_and_table,
)
from flywheel_tpu.sparse_attention.msa.kernels.indexer import (
    indexer_decode_paged_pallas,
    indexer_page_major_top_k_pallas,
    indexer_scores_pallas,
    indexer_top_k_pallas,
    use_v6e_prefill_indexer,
)


def _select_top_k(scores, top_k):
    # JAX top-k preserves score order and prefers lower logical IDs on ties.
    best_scores, blocks = lax.top_k(scores, top_k)
    return jnp.where(best_scores > -jnp.inf, blocks, -1)


def _decode_contiguous(
    index_q, index_k_cache, query_positions, block_table, top_k
):
    """Score physical pages in order and gather the compact page maxima."""
    physical_pages, _, index_dim = index_k_cache.shape
    queries = index_q[0, 0]
    logits = jnp.dot(
        queries,
        index_k_cache.reshape(-1, index_dim).T,
        preferred_element_type=jnp.float32,
    )
    scores = logits.reshape(queries.shape[0], physical_pages, PAGE_SIZE).max(-1)
    page_ids = block_table[0]
    valid = (page_ids >= 0) & (page_ids < physical_pages)
    scores = scores[:, jnp.clip(page_ids, 0, physical_pages - 1)]
    logical = jnp.arange(page_ids.size, dtype=jnp.int32)
    local = query_positions[0, 0] // PAGE_SIZE
    scores = jnp.where(
        valid & (logical <= local),
        jnp.where(logical == local, jnp.inf, scores),
        -jnp.inf,
    )
    return _select_top_k(scores, top_k)[None, None]


@functools.partial(jax.jit, static_argnames=("top_k", "interpret"))
def select_msa_blocks(
    index_q: jax.Array,
    index_k_cache: jax.Array,
    query_positions: jax.Array,
    block_table: jax.Array,
    *,
    top_k: int,
    interpret: bool | None = None,
) -> jax.Array:
    """Rank pages by causal max score, with the local block ranked first.

    Index queries are [B, T, KV heads, index dim]. Index keys are shared
    across groups and stored in [physical pages, 128, index dim].
    Query positions are [B, T], with -1 for padded queries. The int32 block
    table maps each request's logical pages to physical pages and uses -1
    for unused entries. Visible index projections must be finite.

    By default the scoring kernel uses native execution when the process's
    default backend is TPU, and the TPU interpreter otherwise.

    Returns logical page IDs [B, T, KV heads, top_k], padded with -1.
    """
    if index_q.ndim != 4 or not all(index_q.shape):
        raise ValueError(
            "Expected nonempty index_q [B, T, KV heads, index dim]."
        )
    batch, tokens, groups, index_dim = index_q.shape
    check_positions_and_table(query_positions, block_table, batch)
    if query_positions.shape[1] != tokens:
        raise ValueError(
            "query_positions must have one position per index query."
        )
    if (
        index_k_cache.ndim != 3
        or not index_k_cache.shape[0]
        or index_k_cache.shape[1:] != (PAGE_SIZE, index_dim)
    ):
        raise ValueError(
            "Expected one shared index key per physical cache token."
        )
    if index_q.dtype != jnp.bfloat16 or index_k_cache.dtype != jnp.bfloat16:
        raise TypeError("Index projections must use bfloat16.")
    if not 1 <= top_k <= block_table.shape[1]:
        raise ValueError(
            "top_k must be positive and at most pages_per_request."
        )
    if interpret is None:
        interpret = jax.default_backend() != "tpu"

    num_pages = block_table.shape[1]

    def select_paged():
        # Use Pallas for a small selection over many score rows. The v6e
        # scorer can pass its reduced scores to the selector in page order.
        pallas_top_k = (
            not interpret
            and tokens > 1
            and batch * tokens * groups >= 128
            and 128 <= num_pages <= 4096
            and top_k <= 16
        )
        page_major = pallas_top_k and use_v6e_prefill_indexer(
            index_q, num_pages, interpret=interpret
        )
        scores = indexer_scores_pallas(
            index_q,
            index_k_cache,
            query_positions,
            block_table,
            interpret=interpret,
            page_major=page_major,
        )
        if page_major:
            return indexer_page_major_top_k_pallas(scores, top_k).reshape(
                batch, tokens, groups, top_k
            )
        if pallas_top_k:
            return indexer_top_k_pallas(scores, top_k)
        return _select_top_k(scores, top_k)

    physical_pages = index_k_cache.shape[0]
    if (
        not interpret
        and batch == tokens == 1
        and groups <= BF16_TILE_ROWS
        and index_dim == NUM_LANES
        and num_pages >= 128
    ):
        local = query_positions[0, 0] // PAGE_SIZE
        bounded_decode = (
            num_pages <= 4096 and pltpu.get_tpu_info().generation == 6
        )
        paged_decode = select_paged
        if bounded_decode:

            def select_visible():
                scores = indexer_decode_paged_pallas(
                    index_q, index_k_cache, local, block_table
                )
                return _select_top_k(scores, top_k)

            if physical_pages > num_pages or physical_pages == num_pages <= 256:
                return select_visible()
            paged_decode = select_visible
        elif physical_pages > num_pages:
            return select_paged()

        # With matching cache and table capacities, the paged scan crosses
        # over to the physical scan near three quarters on v6e.
        scan_threshold = (physical_pages + 1) // 2
        if bounded_decode and physical_pages == num_pages:
            scan_threshold = (3 * physical_pages + 3) // 4
        scan_cache = (local + 1 >= scan_threshold) & (local < num_pages)
        return lax.cond(
            scan_cache,
            lambda: _decode_contiguous(
                index_q, index_k_cache, query_positions, block_table, top_k
            ),
            paged_decode,
        )
    return select_paged()
