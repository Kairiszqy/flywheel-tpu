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

"""Query-outer block-sparse GQA over the pages selected by the MSA indexer."""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.core.tpu import NUM_LANES, NUM_SUBLANES
from flywheel_tpu.softmax_attention.config import LOG2E, NT_DIM_NUMBERS
from flywheel_tpu.softmax_attention.kernels.decode import lane_broadcast

PAGE_SIZE = 128
MASKED_SCORE = -1e30


def msa_attention_kernel(
    q_ref,
    k_hbm_ref,
    v_hbm_ref,
    schedule_ref,
    out_ref,
    k_ref,
    v_ref,
    k_sem,
    v_sem,
    *,
    top_k: int,
    sm_scale_log2: float,
):
    """Each program attends one query token and one KV head."""
    rows, head_dim = q_ref.shape
    group = pl.program_id(1)
    query = q_ref[...]
    offsets = jnp.arange(PAGE_SIZE, dtype=jnp.int32)[None, :]

    def attend_page(slot, state):
        page = schedule_ref[0, 2 * slot]
        length = schedule_ref[0, 2 * slot + 1]

        def attend(state):
            row_max, row_sum, acc = state
            k_copy = pltpu.make_async_copy(
                k_hbm_ref.at[page, group], k_ref, k_sem
            )
            v_copy = pltpu.make_async_copy(
                v_hbm_ref.at[page, group], v_ref, v_sem
            )
            k_copy.start()
            v_copy.start()
            k_copy.wait()
            scores = (
                lax.dot_general(
                    query,
                    k_ref[...],
                    NT_DIM_NUMBERS,
                    preferred_element_type=jnp.float32,
                )
                * sm_scale_log2
            )
            visible = offsets < length
            scores = jnp.where(visible, scores, MASKED_SCORE)
            next_max = jnp.maximum(
                row_max, lane_broadcast(scores.max(1, keepdims=True), NUM_LANES)
            )
            weights = jnp.where(visible, jnp.exp2(scores - next_max), 0.0)
            rescale = jnp.exp2(row_max - next_max)
            next_sum = row_sum * rescale + lane_broadcast(
                weights.sum(1, keepdims=True), NUM_LANES
            )
            v_copy.wait()
            # Padding in the last cache page need not be initialized.
            values = jnp.where(
                lane_broadcast(visible.T, head_dim), v_ref[...], 0
            )
            pv = jnp.dot(
                weights.astype(v_ref.dtype),
                values,
                preferred_element_type=jnp.float32,
            )
            return (
                next_max,
                next_sum,
                acc * lane_broadcast(rescale, head_dim) + pv,
            )

        return lax.cond(length > 0, attend, lambda state: state, state)

    _, row_sum, acc = lax.fori_loop(
        0,
        top_k,
        attend_page,
        (
            jnp.full((rows, NUM_LANES), MASKED_SCORE, jnp.float32),
            jnp.zeros((rows, NUM_LANES), jnp.float32),
            jnp.zeros((rows, head_dim), jnp.float32),
        ),
    )
    denominator = jnp.where(row_sum > 0, row_sum, 1.0)
    out_ref[...] = (acc / lane_broadcast(denominator, head_dim)).astype(
        out_ref.dtype
    )


def msa_attention_pallas(
    q: jax.Array,
    k_cache: jax.Array,
    v_cache: jax.Array,
    schedule: jax.Array,
    *,
    top_k: int,
    sm_scale: float,
    interpret: bool,
) -> jax.Array:
    """Attend Q [tokens, KV heads, group size, head dimension].

    Each schedule row interleaves physical page IDs and visible token counts.
    A zero count skips a DMA and contributes nothing to the softmax.
    """
    tokens, groups, group_size, head_dim = q.shape
    block_rows = pl.cdiv(group_size, NUM_SUBLANES) * NUM_SUBLANES
    q = jnp.pad(q, ((0, 0), (0, 0), (0, block_rows - group_size), (0, 0)))
    q_spec = pl.BlockSpec(
        (None, None, block_rows, head_dim),
        lambda token, group: (token, group, 0, 0),
    )
    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    schedule_spec = pl.BlockSpec(
        (None, None, 1, schedule.shape[-1]),
        lambda token, group: (token, group, 0, 0),
        memory_space=pltpu.SMEM,
    )
    page = pltpu.VMEM((PAGE_SIZE, head_dim), q.dtype)
    out = pl.pallas_call(
        functools.partial(
            msa_attention_kernel, top_k=top_k, sm_scale_log2=sm_scale * LOG2E
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(tokens, groups),
            in_specs=[q_spec, hbm_spec, hbm_spec, schedule_spec],
            out_specs=q_spec,
            scratch_shapes=(
                page,
                page,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
            ),
        ),
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="flash_msa",
    )(q, k_cache, v_cache, schedule[..., None, :])
    return out[:, :, :group_size, :]
