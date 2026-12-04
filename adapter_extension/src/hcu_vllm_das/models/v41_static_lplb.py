# SPDX-License-Identifier: Apache-2.0
"""Instance-owned V4.1 DP8 static placement, preserving native model behavior.

Only the reviewed MoE factory is replaced in private constructor namespaces.
Native attention, forward, checkpoint iteration and model-state classes remain
the owners. The existing registered outer class supplies the preload/postload
static placement hooks, so no second ModelRegistry publication is needed.
"""
from contextvars import ContextVar

from vllm.models.deepseek_v4.amd import model as native_v4
from vllm.models.deepseek_v41.amd import model as native
from vllm.model_executor.models.interfaces import get_mixture_of_experts_model

from .. import static_eplb_runtime as static
from ..v41_target_engram import HcuV41HostEngram, use_host_target, validate_host_config
from .v41_pcp import (
    _constructor, _BASE_MOE_NATIVE, _REVIEWED_BASE_MOE, _DECODER_NATIVE,
    _BACKBONE_NATIVE, _OUTER_NATIVE, _REVIEWED, check_native_contract,
    _adapter_module, _FP4_BACKBONE_INIT, _fp4_attention,
)

_CONFIG = ContextVar('hcu_v41_static_lplb_constructor', default=None)


def _factory(*args, **kwargs):
    cfg = _CONFIG.get()
    if cfg is None:
        raise RuntimeError('static LPLB factory used outside its owned constructor')
    extra = static.moe_eplb_kwargs(cfg, kwargs.get('prefix', ''))
    return native_v4.FusedMoEFactory(*args, **{**kwargs, **extra})


_BASE_INIT = _constructor(_BASE_MOE_NATIVE, _REVIEWED_BASE_MOE,
                          {'FusedMoEFactory': _factory})


class _StaticBaseMoE(native_v4.DeepseekV4MoE):
    __init__ = _BASE_INIT


class StaticLplbMoE(native.DeepseekV4MoE, _StaticBaseMoE):
    def __init__(self, vllm_config, prefix='', use_sequence_parallel=False):
        token = _CONFIG.set(vllm_config)
        try:
            super().__init__(vllm_config, prefix=prefix,
                             use_sequence_parallel=use_sequence_parallel)
        finally:
            _CONFIG.reset(token)
        static.publish_physical_metadata(self, vllm_config, prefix)


class StaticLplbDecoder(native.DeepseekV4DecoderLayer):
    __init__ = _constructor(_DECODER_NATIVE, _REVIEWED[0],
                           {'DeepseekV4MoE': StaticLplbMoE})


class StaticLplbHostDecoder(native.DeepseekV4DecoderLayer):
    __init__ = _constructor(_DECODER_NATIVE, _REVIEWED[0],
                           {'DeepseekV4MoE': StaticLplbMoE,
                            'Engram': HcuV41HostEngram})


_FP4_LPLB_DECODER_INIT = _constructor(_DECODER_NATIVE, _REVIEWED[0],
    {'DeepseekV4MoE': StaticLplbMoE, '_select_dsv4_attn_cls': _fp4_attention})
_FP4_LPLB_HOST_DECODER_INIT = _constructor(_DECODER_NATIVE, _REVIEWED[0],
    {'DeepseekV4MoE': StaticLplbMoE, '_select_dsv4_attn_cls': _fp4_attention,
     'Engram': HcuV41HostEngram})


def fp4_decoder_init(cfg):
    """Keep the existing FP4 decoder class, post-init bindings and forward."""
    return _FP4_LPLB_HOST_DECODER_INIT if use_host_target(cfg) else _FP4_LPLB_DECODER_INIT


_BACKBONE_INIT = _constructor(_BACKBONE_NATIVE, _REVIEWED[1],
                              {'DeepseekV4DecoderLayer': StaticLplbDecoder})
_HOST_BACKBONE_INIT = _constructor(_BACKBONE_NATIVE, _REVIEWED[1],
                                   {'DeepseekV4DecoderLayer': StaticLplbHostDecoder})


class StaticLplbBackbone(native.DeepseekV4Model):
    def __init__(self, *, vllm_config, prefix=''):
        if _adapter_module('fp4_indexer').applicable(vllm_config):
            _FP4_BACKBONE_INIT(self, vllm_config=vllm_config, prefix=prefix)
        elif use_host_target(vllm_config):
            validate_host_config(vllm_config)
            _HOST_BACKBONE_INIT(self, vllm_config=vllm_config, prefix=prefix)
        else:
            _BACKBONE_INIT(self, vllm_config=vllm_config, prefix=prefix)


class StaticLplbLLM(native.DeepseekV41LLMForCausalLM):
    model_cls = StaticLplbBackbone


_OUTER_INIT = _constructor(_OUTER_NATIVE, _REVIEWED[2],
                          {'DeepseekV41LLMForCausalLM': StaticLplbLLM})


def initialize_static_lplb(model, *, vllm_config, prefix=''):
    """Called only by the registered target wrapper's explicit static entry."""
    from ..v41_pcp_activation import check_health

    check_health()
    check_native_contract()
    static.validate_config(vllm_config)
    if _adapter_module('fp4_indexer').applicable(vllm_config):
        from ..fp4_indexer import preflight
        preflight(vllm_config)
    # Fail on missing, malformed or foreign-topology plans before weights are
    # allocated. Keep this exact object through checkpoint fan-out and routing.
    artifact = static.load_lplb_artifact(vllm_config)
    _OUTER_INIT(model, vllm_config=vllm_config, prefix=prefix)
    moe_model = get_mixture_of_experts_model(model)
    if moe_model is None:
        raise static.StaticEplbError('static LPLB construction lost its native MoE model')
    setattr(moe_model, static._LPLB_ATTR, artifact)
