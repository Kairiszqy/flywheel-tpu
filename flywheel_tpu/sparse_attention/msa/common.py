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

"""Cache layout and metadata shared by MSA entry points."""

import math

import jax.numpy as jnp

PAGE_SIZE = 128
HEAD_DIMS = (128, 256)


def check_kv_caches(k_cache, v_cache):
    if k_cache.ndim != 4 or k_cache.shape != v_cache.shape:
        raise ValueError("Expected matching rank-four K/V caches.")
    if not all(k_cache.shape) or k_cache.shape[-2:] not in (
        (PAGE_SIZE, HEAD_DIMS[0]),
        (PAGE_SIZE, HEAD_DIMS[1]),
    ):
        raise ValueError(
            f"Expected nonempty {PAGE_SIZE}-token K/V pages with head"
            f" dimension in {HEAD_DIMS}."
        )
    if k_cache.dtype != jnp.bfloat16 or v_cache.dtype != jnp.bfloat16:
        raise TypeError("K/V caches must use bfloat16.")


def check_positions_and_table(query_positions, block_table, batch):
    if (
        query_positions.ndim != 2
        or query_positions.shape[0] != batch
        or block_table.ndim != 2
        or block_table.shape[0] != batch
        or not block_table.shape[1]
    ):
        raise ValueError(
            "Expected query_positions [B, T] and a nonempty block_table"
            " [B, pages_per_request]."
        )
    if query_positions.dtype != jnp.int32 or block_table.dtype != jnp.int32:
        raise TypeError("query_positions and block_table must use int32.")


def group_queries(q, k_cache, v_cache, index_q, index_k_cache, sm_scale):
    """Validate shared operands, fold query heads into groups, and set scale."""
    check_kv_caches(k_cache, v_cache)
    if q.ndim != 4 or not all(q.shape):
        raise ValueError("Expected nonempty Q [B, T, query_heads, head_dim].")
    batch, tokens, heads, head_dim = q.shape
    pages, groups, _, key_dim = k_cache.shape
    if head_dim != key_dim or heads % groups:
        raise ValueError(
            "Q and K head dimensions must match, and KV heads must divide Q"
            " heads."
        )
    if q.dtype != jnp.bfloat16:
        raise TypeError("Q must use bfloat16.")
    if index_q.ndim != 4 or index_q.shape[:3] != (batch, tokens, groups):
        raise ValueError(
            "Expected one index query per query token and KV head."
        )
    if index_k_cache.ndim != 3 or index_k_cache.shape[0] != pages:
        raise ValueError(
            "Index keys and main KV must share the same physical pages."
        )
    if sm_scale is None:
        sm_scale = head_dim**-0.5
    if not math.isfinite(sm_scale) or sm_scale <= 0:
        raise ValueError("sm_scale must be finite and positive.")
    return (
        q.reshape(batch * tokens, groups, heads // groups, head_dim),
        sm_scale,
    )
