# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Pair attention RMS with its existing dynamic-token FP8 consumer."""
import logging
import math
import weakref
from functools import cache

import torch
from vllm import envs, ir
from vllm.config import CompilationMode, get_current_vllm_config
from vllm.model_executor.kernels.linear.scaled_mm.triton import TritonFP8ScaledMMLinearKernel
from vllm.model_executor.layers.fusion.quant_activation import get_input_quant_key
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_fp8 import CompressedTensorsW8A8Fp8
from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8DynamicTokenSym

from .adapter_api import adapter_module, optional_adapter_module
from .environment import fp8_fusions_enabled, rms_norm_enabled
from .moe.shared_act_quant import TokenFP8TritonLinearKernel, _quant_contract, enable_shared_prequant
from .rms_norm import HcuRMSNorm

_LOG = logging.getLogger('vllm.' + __name__)
scope = optional_adapter_module('hcu_adapter.rms_fp8_scope')


@cache
def _load_fused():
    try:
        from hcu_adapter.kernels.rms_token_fp8_cpp import module
        return module().apply
    except torch.cuda.OutOfMemoryError:
        raise
    except (ImportError, OSError, RuntimeError) as error:
        _LOG.warning('HCU RMS/token-FP8 unavailable, using native operators: %s', error)
        return None


def _supported(x, weight, epsilon):
    return (isinstance(x, torch.Tensor) and x.device.type == 'cuda'
            # On gfx938/64CU the extra reduction loses to native + LightOp
            # above 64 rows. Leave prefill and larger decode batches native.
            and x.ndim == 2 and 1 <= x.shape[0] <= 64 and x.shape[1] == 5120
            and x.dtype == weight.dtype == torch.bfloat16
            and torch.cuda.current_device() == x.device.index
            and weight.shape == (5120,) and weight.device == x.device
            and x.is_contiguous() and weight.is_contiguous()
            and x.data_ptr() % 16 == 0 and weight.data_ptr() % 16 == 0
            and math.isfinite(epsilon) and epsilon >= 0)


def _bytes_equal(left, right):
    return (left.shape == right.shape and left.dtype == right.dtype
            and torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)))


def _consumer_contract(kernel):
    quantizer = kernel.quant_fp8
    # QuantizedActivation skips the quantizer's Module call. Its instance
    # overrides and hooks must therefore keep the ordinary call path.
    if (quantizer._forward_hooks or quantizer._forward_pre_hooks
            or 'forward' in quantizer.__dict__):
        return None
    return _quant_contract(kernel)


class PairedAttentionFP8RMSNorm(HcuRMSNorm):
    """Retain BF16 output; publish FP8 only after loaded-operator qualification."""

    def __init__(self, original, projection, contract, fused):
        super().__init__(original.hidden_size, original.variance_epsilon,
                         var_hidden_size=original.variance_size_override,
                         has_weight=original.has_weight, dtype=original.weight.dtype)
        self.weight = original.weight
        self.pass_weight, self.pass_weight_add = original.pass_weight, original.pass_weight_add
        self.train(original.training)
        self._projection = weakref.ref(projection)
        self._contract = contract
        self._fused = fused
        self._qualified = None

    def _witness(self):
        try:
            version = self.weight._version
        except RuntimeError:
            # An inference tensor has no mutation counter. Keep its native
            # path rather than reusing qualification after an unseen update.
            return None
        return (self.weight.data_ptr(), version, self.variance_epsilon)

    @torch.inference_mode()
    def _qualify(self, quantizer):
        """Compare after weight loading, outside capture, with real dispatch."""
        generator = torch.Generator(device=self.weight.device).manual_seed(72341)
        try:
            for rows, magnitude in ((1, 1.), (8, 0.), (32, 1e-6),
                                    (64, 8.), (192, 1.), (256, 1.)):
                probe = torch.randn((rows, 5120), dtype=torch.bfloat16,
                    device=self.weight.device, generator=generator).mul_(magnitude)
                reference = super().forward(probe)
                expected_q, expected_s = quantizer(reference)
                actual, q, scales = self._fused(probe, self.weight,
                    self.variance_epsilon, self._contract[0] == 'lightop')
                if not all((_bytes_equal(actual, reference), _bytes_equal(q, expected_q),
                            _bytes_equal(scales, expected_s))):
                    _LOG.warning('HCU RMS/token-FP8 preflight differs from loaded native operators')
                    return False
        except torch.cuda.OutOfMemoryError:
            raise
        except (AttributeError, OSError, TypeError, ValueError, RuntimeError) as error:
            _LOG.warning('HCU RMS/token-FP8 preflight unavailable: %s', error)
            return False
        _LOG.info('HCU RMS/token-FP8 admitted after bitwise native preflight')
        return self._witness()

    def forward(self, x, residual=None):
        projection = self._projection()
        kernel = getattr(getattr(projection, 'scheme', None), 'fp8_linear', None)
        capturing = x.device.type == 'cuda' and torch.cuda.is_current_stream_capturing()
        if (residual is not None or not scope.active() or projection is None
                or not fp8_fusions_enabled() or rms_norm_enabled() or envs.VLLM_BATCH_INVARIANT
                or torch.compiler.is_compiling() or torch.is_grad_enabled()
                or torch.is_autocast_enabled('cuda') or self._forward_hooks or self._forward_pre_hooks
                or projection._forward_pre_hooks or projection._forward_hooks
                or not self.pass_weight or self.variance_size_override is not None
                or ir.ops.rms_norm.get_priority()[:1] != ['vllm_c']
                or type(kernel) is not TokenFP8TritonLinearKernel
                or get_input_quant_key(projection) != kFp8DynamicTokenSym
                or _consumer_contract(kernel) != self._contract
                or (capturing and self._contract[0] == 'lightop' and not self._contract[1])
                or not _supported(x, self.weight, self.variance_epsilon)):
            return super().forward(x, residual)
        if self._qualified is False:
            return super().forward(x, residual)
        witness = self._witness()
        if witness is None:
            return super().forward(x, residual)
        if self._qualified != witness:
            if capturing:
                return super().forward(x, residual)
            self._qualified = self._qualify(kernel.quant_fp8)
            if self._qualified is False:
                return super().forward(x, residual)
        y, codes, scales = self._fused(x, self.weight, self.variance_epsilon,
                                      self._contract[0] == 'lightop')
        scope.publish(y, projection, codes, scales)
        return y


def install_owned_decoder(decoder):
    if scope is None or not fp8_fusions_enabled() or not torch.version.hip:
        return False
    method_type = adapter_module('channel_fp8_empty_linear').HcuDSV41ChannelFP8LinearMethod
    original, projection = decoder.attn_norm, decoder.attn.fused_wqa_wkv
    scheme = getattr(projection, 'scheme', None)
    kernel = getattr(scheme, 'fp8_linear', None)
    if (type(original) is not HcuRMSNorm or original.weight.device.type != 'cuda'
            or original.hidden_size != 5120 or original.weight.dtype != torch.bfloat16
            or not original.has_weight or not original.pass_weight
            or original.variance_size_override is not None or original._forward_hooks or original._forward_pre_hooks
            or projection._forward_hooks or projection._forward_pre_hooks
            or decoder.use_sequence_parallel or decoder.fuse_seam_norm or decoder.mono is not None
            or rms_norm_enabled() or envs.VLLM_BATCH_INVARIANT
            or ir.ops.rms_norm.get_priority()[:1] != ['vllm_c']
            or getattr(decoder.attn, '_wqa_wkv_scale', None) is not None
            or type(projection.quant_method) is not method_type
            or type(scheme) is not CompressedTensorsW8A8Fp8
            or type(kernel) not in (TritonFP8ScaledMMLinearKernel, TokenFP8TritonLinearKernel)
            or kernel.config.activation_quant_key != kFp8DynamicTokenSym
            or kernel.fp8_dtype != torch.float8_e4m3fn
            or getattr(projection, 'requires_unquantized_input', False)):
        return False
    if get_current_vllm_config().compilation_config.mode != CompilationMode.NONE:
        return False
    props = torch.cuda.get_device_properties(original.weight.device)
    if props.gcnArchName.split(':')[0] != 'gfx938' or props.multi_processor_count != 64:
        return False
    contract = _consumer_contract(kernel)
    if contract is None:
        return False
    fused = _load_fused()
    if fused is None or not enable_shared_prequant(projection):
        return False
    decoder.attn_norm = PairedAttentionFP8RMSNorm(original, projection, contract, fused)
    return True
