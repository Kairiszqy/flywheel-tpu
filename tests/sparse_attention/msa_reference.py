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

"""Independent NumPy references for MSA correctness tests."""

import numpy as np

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
