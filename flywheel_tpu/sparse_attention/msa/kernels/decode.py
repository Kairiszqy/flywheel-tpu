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

"""MSA decode with independent page splits and a softmax reduction."""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.core.tpu import NUM_LANES, NUM_SUBLANES
from flywheel_tpu.softmax_attention.config import LOG2E
from flywheel_tpu.sparse_attention.msa.kernels.attention import (
    accumulate_pages,
    group_query_tile,
    page_scratch,
)

PAGES_PER_SPLIT = 4


def msa_decode_kernel(
    q_ref,
    k_hbm_ref,
    v_hbm_ref,
    schedule_ref,
    partial_ref,
    *scratch,
    pages_per_split: int,
    sm_scale_log2: float,
):
    """Process one split for one request and KV head."""
    row_max, row_sum, acc = accumulate_pages(
        q_ref[...],
        pl.program_id(1),
        k_hbm_ref,
        v_hbm_ref,
        schedule_ref,
        *scratch,
        top_k=pages_per_split,
        sm_scale_log2=sm_scale_log2,
    )
    partial_ref[...] = jnp.concatenate((acc, row_max, row_sum), axis=-1)


def merge_splits(partials, head_dim):
    """Merge split softmax states and return zero for padded queries."""
    partial_out = partials[..., :head_dim]
    split_max = partials[..., head_dim : head_dim + 1]
    split_sum = partials[..., head_dim + NUM_LANES : head_dim + NUM_LANES + 1]
    max_score = split_max.max(axis=2, keepdims=True)
    rescale = jnp.exp2(split_max - max_score)
    numerator = (partial_out * rescale).sum(axis=2)
    denominator = (split_sum * rescale).sum(axis=2)
    return numerator / jnp.where(denominator > 0.0, denominator, 1.0)


def msa_decode_pallas(
    q: jax.Array,
    k_cache: jax.Array,
    v_cache: jax.Array,
    schedule: jax.Array,
    *,
    sm_scale: float,
    interpret: bool,
) -> jax.Array:
    """Expose page-split parallelism when each request has one query token."""
    requests, groups, group_size, head_dim = q.shape
    top_k = schedule.shape[-2]
    pages_per_split = min(PAGES_PER_SPLIT, top_k)
    splits = pl.cdiv(top_k, pages_per_split)
    schedule = jnp.pad(
        schedule,
        ((0, 0), (0, 0), (0, splits * pages_per_split - top_k), (0, 0)),
    ).reshape(requests, groups, splits, 1, 2 * pages_per_split)
    schedule = jnp.pad(
        schedule,
        (
            (0, 0),
            (0, 0),
            (0, 0),
            (0, 0),
            (0, -(2 * pages_per_split) % NUM_SUBLANES),
        ),
    )

    q, q_spec = group_query_tile(q)
    rows = q.shape[-2]
    # Pack softmax statistics into full lane vectors beside the numerator.
    partial_width = head_dim + 2 * NUM_LANES

    def split_index(request, group, split):
        return request, group, split, 0, 0

    schedule_spec = pl.BlockSpec(
        (None, None, None, 1, schedule.shape[-1]),
        split_index,
        memory_space=pltpu.SMEM,
    )
    partial_spec = pl.BlockSpec(
        (None, None, None, rows, partial_width), split_index
    )
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    partials = pl.pallas_call(
        functools.partial(
            msa_decode_kernel,
            pages_per_split=pages_per_split,
            sm_scale_log2=sm_scale * LOG2E,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(requests, groups, splits),
            in_specs=[q_spec, hbm, hbm, schedule_spec],
            out_specs=partial_spec,
            scratch_shapes=page_scratch(head_dim, q.dtype),
        ),
        out_shape=jax.ShapeDtypeStruct(
            (requests, groups, splits, rows, partial_width), jnp.float32
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel")
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="flash_msa_decode",
    )(q, k_cache, v_cache, schedule)
    return merge_splits(partials, head_dim)[:, :, :group_size].astype(q.dtype)
