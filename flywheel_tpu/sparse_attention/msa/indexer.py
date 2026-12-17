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

from flywheel_tpu.sparse_attention.msa.common import (
    PAGE_SIZE,
    check_positions_and_table,
)
from flywheel_tpu.sparse_attention.msa.kernels.indexer import (
    indexer_scores_pallas,
)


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
    batch, tokens, _, index_dim = index_q.shape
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
    scores = indexer_scores_pallas(
        index_q,
        index_k_cache,
        query_positions,
        block_table,
        interpret=interpret,
    )
    # JAX top-k preserves score order and prefers lower logical IDs on ties.
    best_scores, blocks = lax.top_k(scores, top_k)
    return jnp.where(best_scores > -jnp.inf, blocks, -1)
