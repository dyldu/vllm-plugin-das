# SPDX-License-Identifier: Apache-2.0
"""Compare PCP8 G4 implementations with a caller's test inputs.

In a validation process, call audit_scores(q, cache, weights, upper, owner,
request_table, width) in place of expanded_logits. The tensors must satisfy
its normal admission rules. Do not mix timings from this diagnostic with
performance runs. Normal inference never imports this module.
"""

import torch


def audit_scores(q, cache, weights, upper, owner, request_table, width):
    """Return bitwise disagreement counts. Never return replacement logits."""
    from hcu_vllm_das.models.hy_v4_flash.pcp_grouped_mqa import grouped_logits
    from hcu_vllm_das.models.hy_v4_flash.pcp_mqa_expand import expanded_logits

    if q.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("compare PCP scores outside graph capture")
    with torch.inference_mode():
        expanded = expanded_logits(q, cache, weights, upper, owner, request_table, width)
        direct = grouped_logits(q, cache, weights, upper, owner, request_table[owner], width)
        if (direct.shape != expanded.shape or direct.dtype != torch.float32
                or expanded.dtype != torch.float32 or direct.device != expanded.device):
            raise ValueError("expected matching float32 G4 score tensors")
        different = direct.view(torch.int32) != expanded.view(torch.int32)
        return {
            "rows": q.shape[0],
            "width": width,
            "requests": request_table.shape[0],
            "scores": direct.numel(),
            "mismatches": torch.count_nonzero(different).item(),
        }
