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

from flywheel_tpu.sparse_attention.msa.common import PAGE_SIZE
from flywheel_tpu.sparse_attention.msa.decode import flash_msa_decode
from flywheel_tpu.sparse_attention.msa.prefill import flash_msa_prefill

M3_QUERY_HEADS = 64
M3_KV_HEADS = 4
M3_HEAD_DIM = 128
M3_INDEX_DIM = 128
M3_TOP_K = 16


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


@functools.partial(jax.jit, static_argnames=("interpret",))
def flash_msa_m3(
    q: jax.Array,
    k_cache: jax.Array,
    v_cache: jax.Array,
    index_q: jax.Array,
    index_k_cache: jax.Array,
    query_positions: jax.Array,
    block_table: jax.Array,
    *,
    interpret: bool = False,
) -> jax.Array:
    """Apply MSA with the MiniMax-M3 attention dimensions and block budget.

    Uses the flash_msa layout with Q [B, T, 64, 128], K/V caches
    [pages, 4, 128, 128], and index queries [B, T, 4, 128]. The index key
    cache has shape [pages, 128, 128], with the single head implicit.
    Each of the four groups serves 16 query heads and selects up to 16
    pages. A narrower block table uses its full width as the budget.

    This is a single-layer operation on projected inputs. The model's
    hidden size of 6144 and 60 layers are handled by the caller.
    """
    if q.ndim != 4 or q.shape[-2:] != (M3_QUERY_HEADS, M3_HEAD_DIM):
        raise ValueError("MiniMax-M3 requires Q [B, T, 64, 128].")
    if (
        k_cache.ndim != 4
        or k_cache.shape[1:]
        != (
            M3_KV_HEADS,
            PAGE_SIZE,
            M3_HEAD_DIM,
        )
        or v_cache.shape != k_cache.shape
    ):
        raise ValueError(
            "MiniMax-M3 requires matching K/V [pages, 4, 128, 128]."
        )
    if index_q.shape != (*q.shape[:2], M3_KV_HEADS, M3_INDEX_DIM):
        raise ValueError("MiniMax-M3 requires index Q [B, T, 4, 128].")
    if index_k_cache.shape != (k_cache.shape[0], PAGE_SIZE, M3_INDEX_DIM):
        raise ValueError("MiniMax-M3 requires index K [pages, 128, 128].")
    if block_table.ndim != 2 or not block_table.shape[1]:
        raise ValueError(
            "Expected a nonempty block table [B, pages_per_request]."
        )
    return flash_msa(
        q,
        k_cache,
        v_cache,
        index_q,
        index_k_cache,
        query_positions,
        block_table,
        top_k=min(M3_TOP_K, block_table.shape[1]),
        interpret=interpret,
    )
