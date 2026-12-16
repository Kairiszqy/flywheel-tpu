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

import jax

from flywheel_tpu.sparse_attention.msa.decode import flash_msa_decode
from flywheel_tpu.sparse_attention.msa.prefill import flash_msa_prefill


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
    forward = (
        flash_msa_decode
        if q.ndim == 4 and q.shape[1] == 1
        else flash_msa_prefill
    )
    return forward(
        q,
        k_cache,
        v_cache,
        index_q,
        index_k_cache,
        query_positions,
        block_table,
        top_k=top_k,
        sm_scale=sm_scale,
        interpret=interpret,
    )
