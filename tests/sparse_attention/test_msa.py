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
from jax.experimental.pallas import tpu as pltpu
import numpy as np
import pytest

from flywheel_tpu.sparse_attention.msa.attention import flash_msa, flash_msa_m3
from flywheel_tpu.sparse_attention.msa.cache_write import msa_cache_write
from flywheel_tpu.sparse_attention.msa.common import PAGE_SIZE
from flywheel_tpu.sparse_attention.msa.decode import flash_msa_decode
from flywheel_tpu.sparse_attention.msa.indexer import select_msa_blocks
from flywheel_tpu.sparse_attention.msa.kernels.attention import msa_attention_pallas
from flywheel_tpu.sparse_attention.msa.kernels.indexer import (
    indexer_page_major_top_k_pallas,
    indexer_top_k_pallas,
)
from flywheel_tpu.sparse_attention.msa.prefill import flash_msa_prefill
from flywheel_tpu.sparse_attention.msa.routing import msa_schedule_from_selection
from tests.sparse_attention.msa_reference import (
    attention_reference,
    select_reference,
)

INTERPRET = jax.default_backend() != "tpu"
V6E = not INTERPRET and pltpu.get_tpu_info().generation == 6


def check_forward(args, top_k, output, sm_scale=None):
    """Compare the indexer and attention independently against NumPy."""
    q, k, v, index_q, index_k, positions, table = args
    positions_host, table_host = np.asarray(positions), np.asarray(table)
    blocks = select_reference(
        np.asarray(index_q, np.float32),
        np.asarray(index_k, np.float32),
        positions_host,
        table_host,
        top_k,
    )
    expected = attention_reference(
        *(np.asarray(x, np.float32) for x in (q, k, v)),
        positions_host,
        table_host,
        blocks,
        sm_scale or q.shape[-1] ** -0.5,
    )
    np.testing.assert_allclose(
        np.asarray(output, np.float32), expected, atol=0.006, rtol=0.015
    )
    np.testing.assert_array_equal(
        select_msa_blocks(index_q, index_k, positions, table, top_k=top_k),
        blocks,
    )


@pytest.mark.parametrize(
    "tokens,pages",
    [
        (2, 18),
        (1, 18),
        (1, 1),
        pytest.param(
            33, 18, marks=pytest.mark.skipif(not V6E, reason="requires TPU v6e")
        ),
        pytest.param(
            33, 32, marks=pytest.mark.skipif(not V6E, reason="requires TPU v6e")
        ),
    ],
)
def test_msa_m3_forward(tokens, pages):
    rng = np.random.default_rng(314)

    def sample(shape):
        return jnp.asarray(rng.normal(size=shape), dtype=jnp.bfloat16)

    q = sample((1, tokens, 64, 128))
    k = sample((pages, 4, 128, 128))
    v = sample(k.shape)
    if pages == 32:
        # The reversed page table maps the partially filled local page to 0.
        k = k.at[0, :, tokens:].set(jnp.nan)
        v = v.at[0, :, tokens:].set(jnp.nan)
    index_q = sample((1, tokens, 4, 128))
    index_k = sample((pages, 128, 128))
    positions = (pages - 1) * 128 + jnp.arange(tokens, dtype=jnp.int32)[None]
    if tokens > 32:
        positions = positions.at[0, 2].set(-1)
    table = jnp.arange(pages - 1, -1, -1, dtype=jnp.int32)[None]
    args = (q, k, v, index_q, index_k, positions, table)
    actual = flash_msa_m3(*args, interpret=INTERPRET)
    assert actual.shape == q.shape
    assert actual.dtype == jnp.bfloat16
    check_forward(args, min(16, pages), actual)


@pytest.mark.skipif(not V6E, reason="requires TPU v6e")
def test_msa_resident_attention_preserves_repeated_physical_pages():
    rng = np.random.default_rng(83)
    q = jnp.asarray(rng.normal(size=(32, 4, 16, 128)), dtype=jnp.bfloat16)
    shape = (32, 4, PAGE_SIZE, 128)
    k = jnp.asarray(rng.normal(size=shape), dtype=jnp.bfloat16)
    v = jnp.asarray(rng.normal(size=shape), dtype=jnp.bfloat16)
    pages = jnp.broadcast_to(jnp.arange(16, dtype=jnp.int32), (32, 4, 16))
    pages = pages.at[7, 2, 3].set(1)
    lengths = jnp.full(pages.shape, PAGE_SIZE, jnp.int32)
    lengths = lengths.at[7, 2, 3].set(7).at[2].set(0)
    schedule = jnp.stack((pages, lengths), axis=-1)

    @jax.jit
    def run(q, k, v, schedule):
        return msa_attention_pallas(
            q, k, v, schedule, sm_scale=128**-0.5, interpret=False
        )

    # Adding an unused physical page selects paged attention for both cases.
    pad = ((0, 1), (0, 0), (0, 0), (0, 0))
    expected = run(q, jnp.pad(k, pad), jnp.pad(v, pad), schedule)
    np.testing.assert_array_equal(run(q, k, v, schedule), expected)
    np.testing.assert_array_equal(expected[2], 0)


@pytest.mark.skipif(not V6E, reason="requires TPU v6e")
@pytest.mark.parametrize("pages", [33, 257, 1024])
def test_msa_vector_page_schedule(pages):
    rng = np.random.default_rng(93)
    table = jnp.asarray(rng.permutation(pages), jnp.int32)[None]
    logical = jnp.asarray(rng.integers(-1, pages, (1, 33, 4, 16)), jnp.int32)
    logical = logical.at[0, -1, 3, :5].set(
        jnp.array([-1, 0, 0, pages - 2, pages - 1])
    )
    positions = jnp.full((1, 33), (pages - 1) * PAGE_SIZE + 11, jnp.int32)
    positions = positions.at[0, 2].set(-1)
    actual = jax.jit(
        lambda *args: msa_schedule_from_selection(*args, interpret=False)
    )(logical, positions, table)
    expected = msa_schedule_from_selection(
        logical, positions, table, interpret=True
    )
    np.testing.assert_array_equal(actual, expected)


def test_msa_m3_rejects_other_index_dimensions():
    q = jax.ShapeDtypeStruct((1, 1, 64, 128), jnp.bfloat16)
    kv = jax.ShapeDtypeStruct((1, 4, 128, 128), jnp.bfloat16)
    index_q = jax.ShapeDtypeStruct((1, 1, 4, 64), jnp.bfloat16)
    index_k = jax.ShapeDtypeStruct((1, 128, 64), jnp.bfloat16)
    metadata = jax.ShapeDtypeStruct((1, 1), jnp.int32)
    with pytest.raises(ValueError, match="MiniMax-M3 requires index Q"):
        flash_msa_m3.trace(q, kv, kv, index_q, index_k, metadata, metadata)


@pytest.mark.parametrize(
    "tokens,head_dim,group_size,top_k",
    [(17, 128, 3, 2), (1, 256, 9, 1), (1, 128, 3, 5), (9, 256, 9, 19)],
)
def test_msa_forward(tokens, head_dim, group_size, top_k):
    rng = np.random.default_rng(80)
    groups = 2
    pages = max(5, top_k)
    local_start = (pages - 1) * PAGE_SIZE
    positions = jnp.array(
        [
            list(range(local_start, local_start + tokens)),
            [1] + [-1] * (tokens - 1),
            [-1] * tokens,
        ],
        dtype=jnp.int32,
    )
    page_ids = rng.permutation(pages + 1)
    table = jnp.array(
        [page_ids[:pages], [page_ids[-1]] + [-1] * (pages - 1), [-1] * pages],
        dtype=jnp.int32,
    )
    local = page_ids[pages - 1]

    def sample(shape):
        return jnp.asarray(rng.normal(size=shape), dtype=jnp.bfloat16)

    q = sample((3, tokens, groups * group_size, head_dim))
    k = (
        sample((pages + 1, groups, PAGE_SIZE, head_dim))
        .at[local, :, tokens:]
        .set(jnp.nan)
    )
    v = sample(k.shape).at[local, :, tokens:].set(jnp.nan)
    index_q = sample((3, tokens, groups, 32))
    index_k = sample((pages + 1, PAGE_SIZE, 32)).at[local, tokens:].set(jnp.nan)
    scale = 0.125 if top_k == 5 else None
    args = (q, k, v, index_q, index_k, positions, table)
    kwargs = dict(top_k=top_k, sm_scale=scale, interpret=INTERPRET)
    forward = flash_msa_decode if tokens == 1 else flash_msa_prefill
    actual = forward(*args, **kwargs)
    check_forward(args, top_k, actual, scale)
    np.testing.assert_array_equal(
        np.asarray(actual)[np.asarray(positions) < 0], 0
    )
    np.testing.assert_array_equal(flash_msa(*args, **kwargs), actual)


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


def test_indexer_across_query_and_page_tiles():
    positions = jnp.full((1, 44), -1, dtype=jnp.int32)
    positions = positions.at[0, :5].set(
        jnp.array(
            [0, 16 * PAGE_SIZE, -1, 35 * PAGE_SIZE, 32 * PAGE_SIZE],
            dtype=jnp.int32,
        )
    )
    positions = positions.at[0, -1].set(34 * PAGE_SIZE)
    table = jnp.full((1, 35), -1, dtype=jnp.int32)
    table = table.at[0, jnp.array([0, 1, 3, 16, 17, 32, 34])].set(
        jnp.array([1, 0, 4, 2, 1, 3, 0], dtype=jnp.int32)
    )
    index_q = jnp.zeros((1, positions.shape[1], 3, 33), dtype=jnp.bfloat16)
    index_q = index_q.at[..., -1].set(jnp.array([1, -1, 0], dtype=jnp.bfloat16))
    index_k = jnp.zeros((4, PAGE_SIZE, 33), dtype=jnp.bfloat16)
    index_k = index_k.at[..., -1].set(
        jnp.array([2, 2, -4, 6], dtype=jnp.bfloat16)[:, None]
    )
    expected = np.full((1, positions.shape[1], 3, 5), -1, dtype=np.int32)
    expected[0, [0, 1, 4, -1]] = [
        [[0, -1, -1, -1, -1]] * 3,
        [[16, 0, 1, -1, -1]] * 3,
        [[32, 0, 1, 17, 16], [32, 16, 0, 1, 17], [32, 0, 1, 16, 17]],
        [[34, 32, 0, 1, 17], [34, 16, 0, 1, 17], [34, 0, 1, 16, 17]],
    ]
    np.testing.assert_array_equal(
        select_msa_blocks(index_q, index_k, positions, table, top_k=5), expected
    )


@pytest.mark.parametrize("tokens", (1, 65))
def test_large_indexer_keeps_logical_order_on_ties(tokens):
    pages, groups, top_k = 131, 4, 5
    table = np.arange(pages - 1, -1, -1, dtype=np.int32)
    table[[0, 3, 128]] = (-1, pages, -1)
    positions = np.full((1, tokens), (pages - 1) * PAGE_SIZE, np.int32)
    if tokens > 1:
        positions[0, :5] = (
            -1,
            0,
            2 * PAGE_SIZE,
            128 * PAGE_SIZE,
            pages * PAGE_SIZE,
        )

    # Equal finite scores exercise ties at the cutoff and across page tiles.
    query = jnp.ones((1, tokens, groups, 128), jnp.bfloat16)
    keys = jnp.ones((pages, PAGE_SIZE, 128), jnp.bfloat16)
    expected = np.full((1, tokens, groups, top_k), -1, dtype=np.int32)
    for token, position in enumerate(positions[0]):
        local = position // PAGE_SIZE
        if 0 <= local < pages:
            earlier = np.flatnonzero(
                (table[:local] >= 0) & (table[:local] < pages)
            )
            picks = (
                [local] if 0 <= table[local] < pages else []
            ) + earlier.tolist()
            picks = picks[:top_k]
            expected[0, token, :, : len(picks)] = picks

    actual = select_msa_blocks(
        query,
        keys,
        jnp.asarray(positions),
        jnp.asarray(table[None]),
        top_k=top_k,
    )
    np.testing.assert_array_equal(actual, expected)


def test_indexer_top_k_matches_float_order():
    scores = jnp.asarray(
        [
            [-0.0, 0.0, 1.0, -0.0, 0.0, 1.0, -jnp.inf, -jnp.inf],
            [jnp.nan, 2.0, jnp.inf, -jnp.inf, 2.0, -jnp.nan, 1.0, 3.0],
        ],
        dtype=jnp.float32,
    )
    values, logical = jax.lax.top_k(scores, 7)
    expected = jnp.where(values > -jnp.inf, logical, -1)
    np.testing.assert_array_equal(
        indexer_top_k_pallas(scores, 7, interpret=INTERPRET), expected
    )


@pytest.mark.skipif(INTERPRET, reason="requires the native prefill pipeline")
@pytest.mark.parametrize("top_k", [16, 17])
def test_prefill_indexer_prefetches_across_output_groups(top_k):
    pages, tokens, groups = 257, 513, 4
    positions = np.full((2, tokens), -1, dtype=np.int32)
    positions[0, :11] = [0, 31, 32, 63, 64, 95, 96, 127, 128, 255, 256]
    positions[1, :7] = [1, 64, 95, 126, 129, 160, 256]
    positions[:, -1] = [128, 32]
    positions = np.where(positions >= 0, positions * PAGE_SIZE + 7, -1)
    positions[1, 7] = pages * PAGE_SIZE
    table = np.full((2, pages), -1, dtype=np.int32)
    table[0, [0, 31, 32, 127, 128, 255, 256]] = [2, 1, 7, 4, 0, 3, 2]
    table[0, [63, 64, 95, 96]] = [3, 2, 0, 1]
    table[1, [1, 32, 64, 95, 126, 129, 160, 256]] = [1, 0, 3, 4, 2, 1, 4, 0]
    rng = np.random.default_rng(233)
    query = rng.integers(-4, 5, (2, tokens, groups, 128)).astype(np.float32)
    keys = rng.integers(-4, 5, (5, PAGE_SIZE, 128)).astype(np.float32)
    expected = select_reference(query, keys, positions, table, top_k)
    actual = select_msa_blocks(
        jnp.asarray(query, dtype=jnp.bfloat16),
        jnp.asarray(keys, dtype=jnp.bfloat16),
        jnp.asarray(positions),
        jnp.asarray(table),
        top_k=top_k,
    )
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "page_major,pages",
    [
        (False, 257),
        pytest.param(
            True,
            257,
            marks=pytest.mark.skipif(not V6E, reason="requires TPU v6e"),
        ),
        pytest.param(
            True,
            1024,
            marks=pytest.mark.skipif(not V6E, reason="requires TPU v6e"),
        ),
        pytest.param(
            True,
            4096,
            marks=pytest.mark.skipif(not V6E, reason="requires TPU v6e"),
        ),
    ],
)
def test_indexer_top_k_matches_lax_across_row_and_page_tiles(page_major, pages):
    pattern = np.array(
        [1.0, -0.0, np.inf, -np.inf, 0.0, np.nan, -np.nan, 2.0], np.float32
    )
    scores = np.resize(pattern, (513, pages))
    scores[1, :] = -np.inf
    # Adjacent FP32 values and ties across page tiles exercise all 16 ranks.
    scores[2, :] = 1
    scores[2, ::31] = np.nextafter(np.float32(1), np.float32(2))
    scores[-1, :] = 0
    scores[-1, [7, 128, 256, pages - 1]] = 1
    scores = jnp.asarray(scores)
    values, ids = jax.lax.top_k(scores, 16)
    expected = jnp.where(values > -jnp.inf, ids, -1)
    if page_major:
        actual = indexer_page_major_top_k_pallas(scores.T[None], 16)[0]
    else:
        actual = indexer_top_k_pallas(scores, 16, interpret=INTERPRET)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.skipif(not V6E, reason="requires TPU v6e")
@pytest.mark.parametrize(
    "pages,physical_pages", [(131, 131), (131, 267), (289, 289)]
)
def test_decode_indexer_visible_page_tiles(pages, physical_pages):
    rng = np.random.default_rng(53)
    q = jnp.asarray(rng.normal(size=(1, 1, 4, 128)), dtype=jnp.bfloat16)
    keys = jnp.asarray(
        rng.normal(size=(physical_pages, PAGE_SIZE, 128)), dtype=jnp.bfloat16
    )
    table = np.full((1, pages), -1, dtype=np.int32)
    table[0, :19] = rng.permutation(physical_pages)[:19]
    table[0, 5] = physical_pages
    table[0, 7] = table[0, 8]
    table[0, [31, 32, 99, pages - 1]] = [1, 2, 3, 4]
    # Exercise empty tiles between valid pages, a partial last tile, and
    # a local page at either side of a tile boundary.
    for page in (-1, 31, 32, 98, 99, pages - 1, pages):
        pos = np.array([[page * PAGE_SIZE + 11]], dtype=np.int32)
        for query in (q, jnp.zeros_like(q)):
            expected = select_reference(
                np.asarray(query, dtype=np.float32),
                np.asarray(keys, dtype=np.float32),
                pos,
                table,
                16,
            )
            actual = select_msa_blocks(
                query, keys, jnp.asarray(pos), jnp.asarray(table), top_k=16
            )
            np.testing.assert_array_equal(actual, expected)


def test_msa_write_prefill_then_decode():
    rng = np.random.default_rng(781)
    table = jnp.array([[4, 2, -1], [1, 3, 0]], dtype=jnp.int32)
    kv_heads, head_dim, index_dim = 2, 128, 64

    def sample(shape):
        return jnp.asarray(rng.normal(size=shape), dtype=jnp.bfloat16)

    cache_shape = (5, kv_heads, PAGE_SIZE, head_dim)
    caches = (
        sample(cache_shape),
        sample(cache_shape),
        sample((5, PAGE_SIZE, index_dim)),
    )
    expected_k, expected_v, expected_index_k = [
        np.array(cache) for cache in caches
    ]
    for positions in (
        jnp.array([[127, 128, 129, 130], [255, 256, -1, -1]], dtype=jnp.int32),
        jnp.array([[131], [257]], dtype=jnp.int32),
    ):
        batch, tokens = positions.shape
        new_k = sample((batch, tokens, kv_heads, head_dim))
        new_v = sample(new_k.shape)
        new_index_k = sample((batch, tokens, index_dim))
        caches = msa_cache_write(
            new_k, new_v, new_index_k, *caches, positions, table
        )
        for request, token in np.argwhere(np.asarray(positions) >= 0):
            logical, offset = divmod(int(positions[request, token]), PAGE_SIZE)
            page = int(table[request, logical])
            expected_k[page, :, offset] = new_k[request, token]
            expected_v[page, :, offset] = new_v[request, token]
            expected_index_k[page, offset] = new_index_k[request, token]
        for cache, expected in zip(
            caches, (expected_k, expected_v, expected_index_k), strict=True
        ):
            np.testing.assert_array_equal(cache, expected)

        k, v, index_k = caches
        q = sample((batch, tokens, 3 * kv_heads, head_dim))
        index_q = sample((batch, tokens, kv_heads, index_dim))
        args = (q, k, v, index_q, index_k, positions, table)
        check_forward(args, 2, flash_msa(*args, top_k=2, interpret=INTERPRET))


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
