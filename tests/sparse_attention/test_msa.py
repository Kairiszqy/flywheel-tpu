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

"""MiniMax block routing, prefill, decode, and cache-write correctness."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from flywheel_tpu.sparse_attention.msa.attention import flash_msa
from flywheel_tpu.sparse_attention.msa.cache_write import msa_cache_write
from flywheel_tpu.sparse_attention.msa.common import PAGE_SIZE
from flywheel_tpu.sparse_attention.msa.decode import flash_msa_decode
from flywheel_tpu.sparse_attention.msa.indexer import select_msa_blocks
from flywheel_tpu.sparse_attention.msa.prefill import flash_msa_prefill

INTERPRET = jax.default_backend() != "tpu"


def reference(q, k, v, index_q, index_k, positions, table, top_k, scale):
    """Score eligible pages, then use a dense softmax over the selected rows."""
    out = np.zeros_like(q)
    picks = np.full((*index_q.shape[:3], top_k), -1, dtype=np.int32)
    groups = index_q.shape[2]
    group_size = q.shape[2] // groups
    for b, row in enumerate(positions):
        for t, pos in enumerate(row):
            if pos < 0:
                continue
            local = pos // PAGE_SIZE
            for g in range(groups):
                eligible = []
                for logical, physical in enumerate(table[b]):
                    if logical > local or physical < 0:
                        continue
                    end = min(PAGE_SIZE, pos + 1 - logical * PAGE_SIZE)
                    score = (index_k[physical, :end] @ index_q[b, t, g]).max()
                    eligible.append(
                        (logical, np.inf if logical == local else score)
                    )
                eligible.sort(key=lambda item: -item[1])
                blocks = [page for page, _ in eligible[:top_k]]
                picks[b, t, g, : len(blocks)] = blocks
                attended_k, attended_v = [], []
                for page in blocks:
                    physical = table[b, page]
                    end = min(PAGE_SIZE, pos + 1 - page * PAGE_SIZE)
                    attended_k.append(k[physical, g, :end])
                    attended_v.append(v[physical, g, :end])
                head = slice(g * group_size, (g + 1) * group_size)
                logits = (q[b, t, head] @ np.concatenate(attended_k).T) * scale
                probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
                probs /= probs.sum(axis=-1, keepdims=True)
                out[b, t, head] = probs @ np.concatenate(attended_v)
    return out, picks


@pytest.mark.parametrize(
    "tokens,head_dim,group_size,top_k",
    [(17, 128, 3, 2), (1, 256, 9, 1), (1, 128, 3, 5)],
)
def test_msa_forward(tokens, head_dim, group_size, top_k):
    rng = np.random.default_rng(80)
    groups = 2
    local_start = 4 * PAGE_SIZE
    positions = jnp.array(
        [
            list(range(local_start, local_start + tokens)),
            [1] + [-1] * (tokens - 1),
            [-1] * tokens,
        ],
        dtype=jnp.int32,
    )
    table = jnp.array(
        [[3, 0, 5, 4, 6], [2, -1, -1, -1, -1], [-1] * 5], dtype=jnp.int32
    )

    def sample(shape):
        return jnp.asarray(rng.normal(size=shape), dtype=jnp.bfloat16)

    q = sample((3, tokens, groups * group_size, head_dim))
    k = sample((7, groups, PAGE_SIZE, head_dim)).at[6, :, tokens:].set(jnp.nan)
    v = sample(k.shape).at[6, :, tokens:].set(jnp.nan)
    index_q = sample((3, tokens, groups, 32))
    index_k = sample((7, PAGE_SIZE, 32)).at[6, tokens:].set(jnp.nan)
    scale = 0.125 if top_k == 5 else None
    expected, blocks = reference(
        *(np.asarray(x, np.float32) for x in (q, k, v, index_q, index_k)),
        np.asarray(positions),
        np.asarray(table),
        top_k,
        scale or head_dim**-0.5,
    )
    args = (q, k, v, index_q, index_k, positions, table)
    kwargs = dict(top_k=top_k, sm_scale=scale, interpret=INTERPRET)
    forward = flash_msa_decode if tokens == 1 else flash_msa_prefill
    actual = forward(*args, **kwargs)
    np.testing.assert_allclose(
        np.asarray(actual, np.float32), expected, atol=0.006, rtol=0.015
    )
    np.testing.assert_array_equal(
        np.asarray(actual)[np.asarray(positions) < 0], 0
    )
    np.testing.assert_array_equal(flash_msa(*args, **kwargs), actual)
    np.testing.assert_array_equal(
        select_msa_blocks(index_q, index_k, positions, table, top_k=top_k),
        blocks,
    )


def test_indexer_reserves_local_page_and_ranks_each_group():
    index_q = jnp.array([[[[1], [-1]]]], dtype=jnp.bfloat16)
    index_k = jnp.broadcast_to(
        jnp.array([8, -8, 0, 100], dtype=jnp.bfloat16)[:, None, None],
        (4, PAGE_SIZE, 1),
    )
    index_k = index_k.at[2, 1:, 0].set(1000)
    positions = jnp.array([[2 * PAGE_SIZE]], dtype=jnp.int32)
    table = jnp.array([[0, 1, 2, 3]], dtype=jnp.int32)
    np.testing.assert_array_equal(
        select_msa_blocks(index_q, index_k, positions, table, top_k=2),
        [[[[2, 0], [2, 1]]]],
    )


def test_cache_write_crosses_pages_and_preserves_other_rows():
    k = jnp.full((4, 2, PAGE_SIZE, 128), -1, dtype=jnp.bfloat16)
    v = k - 1
    index_k = jnp.full((4, PAGE_SIZE, 32), -3, dtype=jnp.bfloat16)
    new_k = jnp.broadcast_to(
        jnp.arange(12, dtype=jnp.bfloat16).reshape(2, 3, 2, 1), (2, 3, 2, 128)
    )
    new_v = new_k + 16
    new_index_k = jnp.broadcast_to(
        jnp.arange(6, dtype=jnp.bfloat16).reshape(2, 3, 1), (2, 3, 32)
    )
    positions = jnp.array(
        [[PAGE_SIZE - 1, PAGE_SIZE, -1], [1, -1, -1]], dtype=jnp.int32
    )
    table = jnp.array([[3, 1], [0, -1]], dtype=jnp.int32)
    updated = msa_cache_write(
        new_k, new_v, new_index_k, k, v, index_k, positions, table
    )

    expected_k, expected_v, expected_index_k = [
        np.array(x) for x in (k, v, index_k)
    ]
    for b, t, page, offset in (
        (0, 0, 3, PAGE_SIZE - 1),
        (0, 1, 1, 0),
        (1, 0, 0, 1),
    ):
        expected_k[page, :, offset] = new_k[b, t]
        expected_v[page, :, offset] = new_v[b, t]
        expected_index_k[page, offset] = new_index_k[b, t]
    for actual, expected in zip(
        updated, (expected_k, expected_v, expected_index_k), strict=True
    ):
        np.testing.assert_array_equal(actual, expected)
