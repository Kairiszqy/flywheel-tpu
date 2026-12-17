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

import jax.numpy as jnp

from flywheel_tpu.sparse_attention.msa.common import PAGE_SIZE
from flywheel_tpu.sparse_attention.msa.indexer import select_msa_blocks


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
    batch, tokens, groups, _ = logical.shape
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
        batch * tokens, groups, top_k, 2
    )
