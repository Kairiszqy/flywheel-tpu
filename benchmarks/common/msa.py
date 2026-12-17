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

"""Independent NumPy references and an XLA indexer baseline for MSA."""

import jax.numpy as jnp
import numpy as np
from jax import lax

from flywheel_tpu.sparse_attention.msa.common import PAGE_SIZE


def select_reference(index_q, index_k, positions, table, top_k):
    """Rank valid logical pages using the visible prefix of each page."""
    picks = np.full((*index_q.shape[:3], top_k), -1, dtype=np.int32)
    for request, row in enumerate(positions):
        for token, pos in enumerate(row):
            if not 0 <= pos < table.shape[1] * PAGE_SIZE:
                continue
            local = pos // PAGE_SIZE
            for group in range(index_q.shape[2]):
                eligible = []
                for logical, physical in enumerate(table[request, : local + 1]):
                    if not 0 <= physical < index_k.shape[0]:
                        continue
                    end = min(PAGE_SIZE, pos + 1 - logical * PAGE_SIZE)
                    scores = (
                        index_k[physical, :end] @ index_q[request, token, group]
                    )
                    score = np.inf if logical == local else scores.max()
                    eligible.append((logical, score))
                eligible.sort(key=lambda item: -item[1])
                blocks = [page for page, _ in eligible[:top_k]]
                picks[request, token, group, : len(blocks)] = blocks
    return picks


def attention_reference(q, k, v, positions, table, blocks, scale):
    """Evaluate dense FP32 softmax over each query group's selected rows."""
    out = np.zeros_like(q)
    groups = blocks.shape[2]
    group_size = q.shape[2] // groups
    for request, row in enumerate(positions):
        for token, pos in enumerate(row):
            for group, selected in enumerate(blocks[request, token]):
                attended_k, attended_v = [], []
                for logical in selected[selected >= 0]:
                    physical = table[request, logical]
                    end = min(PAGE_SIZE, pos + 1 - logical * PAGE_SIZE)
                    attended_k.append(k[physical, group, :end])
                    attended_v.append(v[physical, group, :end])
                if attended_k:
                    head = slice(group * group_size, (group + 1) * group_size)
                    query = q[request, token, head]
                    logits = (query @ np.concatenate(attended_k).T) * scale
                    weights = np.exp(
                        logits - logits.max(axis=-1, keepdims=True)
                    )
                    weights /= weights.sum(axis=-1, keepdims=True)
                    out[request, token, head] = weights @ np.concatenate(
                        attended_v
                    )
    return out


def xla_indexer(index_q, index_k, positions, table, *, top_k):
    """The original tiled JAX page scorer, with the same top-k contract."""
    _, tokens, groups, index_dim = index_q.shape
    pages = table.shape[1]
    tile = min(tokens, 16)
    padding = -tokens % tile
    logical = jnp.arange(pages, dtype=jnp.int32)
    keys_at = logical[:, None] * PAGE_SIZE + jnp.arange(PAGE_SIZE)[None, :]

    def route_request(operands):
        queries, positions, page_ids = operands
        valid = (page_ids >= 0) & (page_ids < index_k.shape[0])
        keys = index_k[jnp.clip(page_ids, 0, index_k.shape[0] - 1)]
        keys = keys.reshape(-1, index_dim)
        queries = jnp.pad(queries, ((0, padding), (0, 0), (0, 0)))
        positions = jnp.pad(positions, (0, padding), constant_values=-1)

        def route_tile(operands):
            query, position = operands
            scores = jnp.dot(
                query.reshape(tile * groups, index_dim),
                keys.T,
                preferred_element_type=jnp.float32,
            ).reshape(tile, groups, pages, PAGE_SIZE)
            local = position // PAGE_SIZE
            eligible = (
                (local[:, None] >= 0)
                & (local[:, None] < pages)
                & valid[None, :]
            )
            visible = eligible[..., None] & (keys_at <= position[:, None, None])
            scores = jnp.where(visible[:, None], scores, -jnp.inf).max(-1)
            is_local = eligible & (logical == local[:, None])
            best, blocks = lax.top_k(
                jnp.where(is_local[:, None], jnp.inf, scores), top_k
            )
            return jnp.where(best > -jnp.inf, blocks, -1)

        picks = lax.map(
            route_tile,
            (
                queries.reshape(-1, tile, groups, index_dim),
                positions.reshape(-1, tile),
            ),
        )
        return picks.reshape(-1, groups, top_k)[:tokens]

    return lax.map(route_request, (index_q, positions, table))
