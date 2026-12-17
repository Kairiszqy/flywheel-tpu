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

"""MiniMax Sparse Attention decode on a paged KV cache."""

import functools

import jax

from flywheel_tpu.sparse_attention.msa.common import group_queries
from flywheel_tpu.sparse_attention.msa.kernels.decode import msa_decode_pallas
from flywheel_tpu.sparse_attention.msa.routing import msa_page_schedule


@functools.partial(jax.jit, static_argnames=("top_k", "sm_scale", "interpret"))
def flash_msa_decode(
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
    """Apply causal MSA to one paged query token per request in parallel splits.

    Uses the operand layout of flash_msa. Positions of -1 produce zero output.
    """
    grouped_q, scale = group_queries(
        q, k_cache, v_cache, index_q, index_k_cache, sm_scale
    )
    if q.shape[1] != 1:
        raise ValueError(
            "MSA decode requires exactly one query token per request."
        )
    schedule = msa_page_schedule(
        index_q,
        index_k_cache,
        query_positions,
        block_table,
        top_k,
        interpret=interpret,
    )
    out = msa_decode_pallas(
        grouped_q,
        k_cache,
        v_cache,
        schedule,
        sm_scale=scale,
        interpret=interpret,
    )
    return out.reshape(q.shape)
