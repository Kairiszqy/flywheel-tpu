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

"""Correctness tests for the fused TPU v6e indexer benchmark."""

from functools import partial

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu
import numpy as np
import pytest

from benchmarks.sparse_attention.msa_fused_indexer import fused_select
from flywheel_tpu.sparse_attention.msa.common import PAGE_SIZE
from tests.sparse_attention.msa_reference import select_reference

V6E = jax.default_backend() == "tpu" and pltpu.get_tpu_info().generation == 6
pytestmark = pytest.mark.skipif(not V6E, reason="requires TPU v6e")


@pytest.mark.parametrize("interleave", [False, True])
def test_fused_indexer_across_query_and_key_tiles(interleave):
    top_k = 16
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
    query[0] = 0
    expected = select_reference(query, keys, positions, table, top_k)
    args = (
        jnp.asarray(query, dtype=jnp.bfloat16),
        jnp.asarray(keys, dtype=jnp.bfloat16),
        jnp.asarray(positions),
        jnp.asarray(table),
    )
    run = jax.jit(
        partial(fused_select, k=top_k, interpret=False, interleave=interleave)
    )
    np.testing.assert_array_equal(run(*args), expected)


def test_fused_indexer_single_key_tile():
    query = jnp.ones((1, 32, 4, 128), jnp.bfloat16)
    keys = jnp.ones((2, PAGE_SIZE, 128), jnp.bfloat16)
    positions = jnp.full((1, 32), 127 * PAGE_SIZE + 3, dtype=jnp.int32)
    positions = positions.at[0, 0].set(-1)
    table = jnp.full((1, 128), -1, dtype=jnp.int32)
    table = table.at[0, jnp.array([0, 64, 127])].set(jnp.array([0, 1, 0]))
    expected = np.full((1, 32, 4, 16), -1, dtype=np.int32)
    expected[:, 1:, :, :3] = [127, 0, 64]
    run = jax.jit(partial(fused_select, interpret=False))
    np.testing.assert_array_equal(run(query, keys, positions, table), expected)
