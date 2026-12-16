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

"""Chunked prefill over the block table selected by the MSA indexer."""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.core.tpu import NUM_SUBLANES
from flywheel_tpu.softmax_attention.config import LOG2E
from flywheel_tpu.sparse_attention.msa.kernels.attention import (
    accumulate_pages,
    group_query_tile,
    normalize_rows,
    page_scratch,
)


def msa_prefill_kernel(
    q_ref,
    k_hbm_ref,
    v_hbm_ref,
    schedule_ref,
    out_ref,
    *scratch,
    top_k: int,
    sm_scale_log2: float,
):
    """Each program accumulates all selected pages for one token and group."""
    _, row_sum, acc = accumulate_pages(
        q_ref[...],
        pl.program_id(1),
        k_hbm_ref,
        v_hbm_ref,
        schedule_ref,
        *scratch,
        top_k=top_k,
        sm_scale_log2=sm_scale_log2,
    )
    out_ref[...] = normalize_rows(acc, row_sum).astype(out_ref.dtype)


def msa_prefill_pallas(
    q: jax.Array,
    k_cache: jax.Array,
    v_cache: jax.Array,
    schedule: jax.Array,
    *,
    sm_scale: float,
    interpret: bool,
) -> jax.Array:
    """Attend Q [tokens, KV heads, group size, head dimension].

    Schedule entries pair a physical page ID with a visible token count.
    A zero count skips the page.
    """
    tokens, groups, group_size, head_dim = q.shape
    top_k = schedule.shape[-2]
    schedule = schedule.reshape(tokens, groups, 2 * top_k)
    schedule = jnp.pad(
        schedule, ((0, 0), (0, 0), (0, -(2 * top_k) % NUM_SUBLANES))
    )
    q, q_spec = group_query_tile(q)
    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    schedule_spec = pl.BlockSpec(
        (None, None, 1, schedule.shape[-1]),
        lambda token, group: (token, group, 0, 0),
        memory_space=pltpu.SMEM,
    )
    out = pl.pallas_call(
        functools.partial(
            msa_prefill_kernel, top_k=top_k, sm_scale_log2=sm_scale * LOG2E
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(tokens, groups),
            in_specs=[q_spec, hbm_spec, hbm_spec, schedule_spec],
            out_specs=q_spec,
            scratch_shapes=page_scratch(head_dim, q.dtype),
        ),
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="flash_msa_prefill",
    )(q, k_cache, v_cache, schedule[..., None, :])
    return out[:, :, :group_size, :]
