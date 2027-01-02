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

"""Edge cases for the native v6e main-attention pipeline."""

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu
import numpy as np
import pytest

from flywheel_tpu.sparse_attention.msa.common import PAGE_SIZE
from flywheel_tpu.sparse_attention.msa.kernels.attention import msa_attention_pallas


@pytest.mark.parametrize("tokens", [1, 17])
def test_v6e_attention_preserves_sparse_schedule(tokens):
    if jax.default_backend() != "tpu" or pltpu.get_tpu_info().generation != 6:
        pytest.skip("requires TPU v6e")

    rng = np.random.default_rng(172)
    q = jnp.asarray(rng.normal(size=(tokens, 4, 16, 128)), jnp.bfloat16)
    shape = (37, 4, PAGE_SIZE, 128)
    k = jnp.asarray(rng.normal(size=shape), jnp.bfloat16)
    v = jnp.asarray(rng.normal(size=shape), jnp.bfloat16)
    k = k.at[3, 2, 7:].set(jnp.nan)
    v = v.at[3, 2, 7:].set(jnp.nan)

    schedule = np.full((tokens, 4, 16, 2), (-1, 0), np.int32)
    # Include an empty pair, an empty partner, duplicate physical pages and
    # partial pages. Seventeen tokens also crosses the 64-work grid boundary.
    schedule[0, 2, [0, 3, 8]] = [[3, 7], [19, PAGE_SIZE], [3, 2]]
    if tokens > 1:
        schedule[1:, :, [0, 4, 9]] = [[25, PAGE_SIZE], [17, 113], [13, 11]]
        schedule[-1, 0] = (-1, 0)

    scale = 0.11
    run = jax.jit(
        lambda q, k, v, s: msa_attention_pallas(
            q, k, v, s, sm_scale=scale, interpret=False
        )
    )
    actual = np.asarray(run(q, k, v, jnp.asarray(schedule)), np.float32)
    q, k, v = [np.asarray(array, np.float32) for array in (q, k, v)]
    expected = np.zeros_like(q)
    for token in range(tokens):
        for group in range(4):
            pages = schedule[token, group]
            pages = pages[pages[:, 1] > 0]
            if len(pages) == 0:
                continue
            keys = np.concatenate(
                [k[page, group, :length] for page, length in pages]
            )
            values = np.concatenate(
                [v[page, group, :length] for page, length in pages]
            )
            scores = (q[token, group] @ keys.T) * scale
            weights = np.exp(scores - scores.max(-1, keepdims=True))
            expected[token, group] = (weights @ values) / weights.sum(
                -1, keepdims=True
            )

    np.testing.assert_allclose(actual, expected, atol=0.003, rtol=0.015)
    np.testing.assert_array_equal(actual[0, [0, 1, 3]], 0)
