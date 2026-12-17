# SPDX-License-Identifier: Apache-2.0
"""Limit capture to the native, shared V4.1 BF16 output projection."""
import torch

_VOCAB = 129280
_HIDDEN = 5120


def plain_head(target, draft, device):
    """Only capture the exact unscaled, full-vocab, unquantized TP1 projection."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead, UnquantizedEmbeddingMethod,
    )
    from vllm.models.deepseek_v41.amd.dspark import DSparkDeepseekV4ForCausalLM

    from ..models.dsv41_dspark import HcuDSparkDeepseekV41ForCausalLM
    from ..models.v41_pcp import native, native_vl
    from ..quantization.v41_int8_consumer import native_module_call, original_method

    llm = getattr(target, "language_model", None)
    head = getattr(llm, "lm_head", None)
    if (type(head) is not ParallelLMHead
            or type(draft) is not HcuDSparkDeepseekV41ForCausalLM
            or head is not getattr(draft, "lm_head", None) or head.tp_size != 1
            or getattr(head, "bias", None) is not None
            or not original_method(target, "compute_logits", native_vl.DeepseekV41ForCausalLM.compute_logits)
            or not original_method(llm, "compute_logits", native.DeepseekV41LLMForCausalLM.compute_logits)
            or not original_method(draft, "compute_logits", DSparkDeepseekV4ForCausalLM.compute_logits)
            or not original_method(draft, "compute_draft_logits", DSparkDeepseekV4ForCausalLM.compute_draft_logits)):
        return False
    method = head.quant_method
    if (type(method) not in (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
            or not original_method(method, "apply", type(method).apply)):
        return False
    for proc in (getattr(llm, "logits_processor", None), getattr(draft, "logits_processor", None)):
        if (type(proc) is not LogitsProcessor or not native_module_call(proc)
                or proc.scale != 1.0 or proc.logits_as_input or proc.soft_cap is not None
                or proc.vocab_size != _VOCAB or proc.org_vocab_size != _VOCAB
                or proc.head_dtype not in (None, torch.bfloat16)
                or not all(original_method(proc, name, getattr(LogitsProcessor, name))
                           for name in ("forward", "_get_logits", "_apply_head"))):
            return False
    w = head.weight
    return (w.shape == (_VOCAB, _HIDDEN) and w.dtype == torch.bfloat16
            and w.is_contiguous() and w.device == device and not w.is_neg())
