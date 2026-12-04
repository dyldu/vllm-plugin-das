"""CPU static placement ownership, native FP8 checkpoint fan-out and metadata."""
from types import SimpleNamespace as NS

import pytest
import torch
from compressed_tensors.quantization import QuantizationStrategy

from hcu_vllm_das import static_eplb_runtime as runtime
from hcu_vllm_das.models import v41_pcp as models
from hcu_vllm_das.models import v41_static_lplb as owned
from hcu_vllm_das.quantization.channel_fp8_moe import HcuDSV41ChannelFP8MoEMethod
from hcu_vllm_das.quantization.dsv41_channel_fp8 import HcuDSV41ChannelFP8Config
from hcu_vllm_das.static_lplb_artifact import load_static_lplb_artifact
from vllm.model_executor.layers.fused_moe import RoutedExperts
from test_pcp_merge_contracts import publication


def config():
    hf = NS(model_type='deepseek_v41', num_hidden_layers=40, n_routed_experts=384,
            num_experts_per_tok=6, hidden_size=5120, moe_intermediate_size=2304)
    return NS(additional_config={'hcu_static_eplb': dict(static_probs_path='/tmp/probs.pt',
              static_probs_ep_size=8, num_redundant_experts=32)},
        model_config=NS(hf_config=hf, model='/models/fp8', enforce_eager=False,
                        quantization='hcu_dsv41_channel_fp8'),
        quant_config=HcuDSV41ChannelFP8Config.__new__(HcuDSV41ChannelFP8Config),
        parallel_config=NS(tensor_parallel_size=1, data_parallel_size=8,
            prefill_context_parallel_size=1, pipeline_parallel_size=1,
            decode_context_parallel_size=1, enable_expert_parallel=True,
            enable_eplb=False, enable_elastic_ep=False, enable_dbo=False,
            expert_placement_strategy='linear', all2all_backend='deepep_low_latency',
            eplb_config=NS(num_redundant_experts=0), num_ubatches=0),
        kernel_config=NS(moe_backend='deep_gemm', monokernel=False),
        cache_config=NS(swa_bounded_replay=False), use_v2_model_runner=True,
        speculative_config=None, lora_config=None)


@pytest.fixture
def cfg(monkeypatch):
    monkeypatch.setenv('VLLM_HCU_DSV41_STATIC_LPLB', '1')
    monkeypatch.setenv('VLLM_MOE_ROUTING_SIMULATION_STRATEGY', '')
    return config()


def test_explicit_options_and_target_only_scope(cfg):
    options = runtime.read_options(cfg)
    assert options.static_dispatch_policy == 'weighted' and not options.recording
    assert runtime.validate_config(cfg)
    assert runtime.moe_eplb_kwargs(cfg, 'model.layers.39.ffn.experts') == {
        'enable_eplb': True, 'num_redundant_experts': 32}
    assert runtime.moe_eplb_kwargs(cfg, 'model.layers.40.ffn.experts') == {}
    cfg.additional_config['_hcu_dsv41_dspark_agrs'] = {'owner': 'hcu_dsv41_dspark_agrs_v1'}
    assert runtime.moe_eplb_kwargs(cfg, 'model.layers.0.ffn.experts') == {}


@pytest.mark.parametrize('owner,field,value', [
    ('parallel_config', 'enable_eplb', True),
    ('parallel_config', 'enable_ep_weight_filter', True),
    ('parallel_config', 'data_parallel_size', 16),
    ('parallel_config', 'prefill_context_parallel_size', 8),
    ('parallel_config', 'enable_dbo', True),
    ('parallel_config', 'expert_placement_strategy', 'round_robin'),
    ('parallel_config', 'all2all_backend', 'deepep_high_throughput'),
    ('kernel_config', 'moe_backend', 'deep_gemm_mega_moe'),
])
def test_other_ownership_contracts_fail_before_allocation(cfg, owner, field, value):
    setattr(getattr(cfg, owner), field, value)
    with pytest.raises(runtime.StaticEplbError):
        runtime.validate_config(cfg)


def test_foreign_source_ep_and_missing_owner_are_explicit(cfg, monkeypatch):
    cfg.additional_config['hcu_static_eplb']['static_probs_ep_size'] = 16
    with pytest.raises(runtime.StaticEplbError, match='recompute'):
        runtime.validate_config(cfg)
    cfg.additional_config['hcu_static_eplb']['static_probs_ep_size'] = 8
    monkeypatch.setenv('VLLM_HCU_DSV41_STATIC_LPLB', '0')
    with pytest.raises(runtime.StaticEplbError, match='select the owned model'):
        runtime.validate_config(cfg)


@pytest.mark.parametrize('extra', [dict(expert_map_path='/tmp/map.json'),
    dict(expert_map_record_path='/tmp/out.json'), dict(static_dispatch_policy='nearest'),
    dict(static_probs_ep_size=True)])
def test_probabilities_cannot_mix_with_legacy_policy_or_calibration(cfg, extra):
    cfg.additional_config['hcu_static_eplb'].update(extra)
    with pytest.raises(runtime.StaticEplbError):
        runtime.read_options(cfg)


def test_factory_uses_physical_slots_without_mutating_native_factory(cfg, monkeypatch):
    calls = []
    native_factory = owned.native_v4.FusedMoEFactory
    monkeypatch.setattr(owned.native_v4, 'FusedMoEFactory', lambda *a, **kw: calls.append(kw))
    token = owned._CONFIG.set(cfg)
    try:
        owned._factory(num_experts=384, prefix='model.layers.3.ffn.experts')
    finally:
        owned._CONFIG.reset(token)
    assert calls == [dict(num_experts=384, prefix='model.layers.3.ffn.experts',
                          enable_eplb=True, num_redundant_experts=32)]
    assert owned._BASE_INIT.__globals__['FusedMoEFactory'] is owned._factory
    assert owned._BASE_MOE_NATIVE.__globals__['FusedMoEFactory'] is not owned._factory
    assert native_factory is not owned._factory
    with pytest.raises(RuntimeError, match='outside'):
        owned._factory(num_experts=384)


def test_registered_entry_selects_only_weighted_owner(cfg, monkeypatch):
    calls = []
    monkeypatch.setattr(owned, 'initialize_static_lplb', lambda model, **kw: calls.append(kw))
    outer = models.HcuV41PcpForCausalLM.__new__(models.HcuV41PcpForCausalLM)
    models.HcuV41PcpForCausalLM.__init__(outer, vllm_config=cfg, prefix='')
    assert calls == [dict(vllm_config=cfg, prefix='')]
    assert outer._hcu_static_eplb_config is cfg


def test_explicit_model_owner_cannot_silently_skip_missing_probabilities(cfg, monkeypatch):
    from hcu_vllm_das import v41_pcp_activation
    monkeypatch.setattr(v41_pcp_activation, 'static_lplb_enabled', lambda: True)
    cfg.additional_config = {}
    outer = models.HcuV41PcpForCausalLM.__new__(models.HcuV41PcpForCausalLM)
    with pytest.raises(runtime.StaticEplbError, match='requires.*static_probs_path'):
        models.HcuV41PcpForCausalLM.__init__(outer, vllm_config=cfg)


def test_static_env_publishes_the_existing_owner_and_latches_policy(publication, monkeypatch):
    from hcu_adapter.extensions import ExtensionCommitError
    activation, context, selected_workers, registry = publication
    monkeypatch.setenv('VLLM_HCU_DSV41_PCP_ATTENTION', '0')
    monkeypatch.setenv('VLLM_HCU_DSV41_STATIC_LPLB', '1')
    activation.activate_extension(context)
    assert not selected_workers
    assert registry.models[activation._ARCH].module_name == activation._PLUGIN[0]
    assert activation.policy_factor() == (False, False, 'static_lplb')
    activation.check_health()
    monkeypatch.setenv('VLLM_HCU_DSV41_STATIC_LPLB', '0')
    with pytest.raises(ExtensionCommitError, match='restart'):
        activation.check_health()


def test_generic_fp8_admits_only_checked_static_physical_capacity(cfg, monkeypatch):
    monkeypatch.setattr('vllm.config.get_current_vllm_config', lambda: cfg)
    parallel = NS(enable_eplb=False, tp_size=1, dp_size=8, pcp_size=1, ep_size=8,
                  use_deepep_ll_kernels=True, use_deepep_ht_kernels=False,
                  all2all_backend='deepep_low_latency')
    moe = NS(moe_parallel_config=parallel, activation=NS(value='silu'),
             is_act_and_mul=True, moe_backend='deep_gemm', num_logical_experts=384,
             num_experts=416, num_local_experts=52)
    weight = NS(strategy=QuantizationStrategy.CHANNEL, num_bits=8, type='float',
                dynamic=False, block_structure=None)
    activation = NS(strategy=QuantizationStrategy.TOKEN, num_bits=8, type='float', dynamic=True)
    method = HcuDSV41ChannelFP8MoEMethod(weight, activation, moe, 'model.layers.1.ffn.experts')
    assert method.supports_eplb and method._backend_mode == 'll'
    moe.num_experts, moe.num_local_experts = 408, 51
    with pytest.raises(ValueError, match='physical capacity'):
        HcuDSV41ChannelFP8MoEMethod(weight, activation, moe, 'model.layers.1.ffn.experts')
    cfg.parallel_config.enable_eplb = True
    with pytest.raises(runtime.StaticEplbError, match='both cannot be active'):
        _ = method.supports_eplb


def test_owned_constructor_retains_native_attention_and_engram():
    namespace = owned.StaticLplbDecoder.__init__.__globals__
    assert namespace['_select_dsv4_attn_cls'] is owned.native._select_dsv4_attn_cls
    assert namespace['Engram'] is owned.native.Engram
    assert namespace['DeepseekV4MoE'] is owned.StaticLplbMoE
    assert owned._DECODER_NATIVE.__globals__['DeepseekV4MoE'] is owned.native.DeepseekV4MoE


def test_fp4_backbone_keeps_existing_decoder_class(cfg, monkeypatch):
    calls = []
    monkeypatch.setattr(owned, '_adapter_module', lambda _: NS(applicable=lambda _: True))
    monkeypatch.setattr(owned, '_FP4_BACKBONE_INIT', lambda model, **kw: calls.append(kw))
    backbone = owned.StaticLplbBackbone.__new__(owned.StaticLplbBackbone)
    owned.StaticLplbBackbone.__init__(backbone, vllm_config=cfg)
    assert calls == [dict(vllm_config=cfg, prefix='')]
    namespace = owned._FP4_LPLB_DECODER_INIT.__globals__
    assert namespace['_select_dsv4_attn_cls'] is models._fp4_attention
    assert namespace['DeepseekV4MoE'] is owned.StaticLplbMoE
    assert models._FP4_BACKBONE_INIT.__globals__['DeepseekV4DecoderLayer'] is models.HcuV41Fp4DecoderLayer


def test_fp4_decoder_keeps_existing_post_init_bindings(cfg, monkeypatch):
    from hcu_vllm_das import shared_expert_int8, rms_int8
    from hcu_vllm_das.moe import router_stagger
    calls = []

    def initialize(layer, *args, **kwargs):
        torch.nn.Module.__init__(layer)
        layer.ffn = NS()
        layer.attn = NS(_int8_wq_b_direct=None)
        layer.use_sequence_parallel = False
        calls.append('static_init')

    monkeypatch.setattr(models, 'validate_config', lambda _: False)
    monkeypatch.setattr(owned, 'fp4_decoder_init', lambda _: initialize)
    monkeypatch.setattr(shared_expert_int8, 'bind_shared_expert', lambda *a: calls.append('shared'))
    monkeypatch.setattr(router_stagger, 'bind_router', lambda *a: calls.append('router'))
    monkeypatch.setattr(rms_int8, 'install_owned_decoder', lambda *a: calls.append('norm') or True)
    layer = models.HcuV41Fp4DecoderLayer.__new__(models.HcuV41Fp4DecoderLayer)
    models.HcuV41Fp4DecoderLayer.__init__(layer, cfg)
    assert calls == ['static_init', 'shared', 'router', 'norm']
    assert layer._hcu_paired_attention_norm


def test_real_core_ll_metadata_sizes_416_physical_experts():
    from vllm.distributed.device_communicators.all2all import DeepEPLLAll2AllManager
    manager = DeepEPLLAll2AllManager.__new__(DeepEPLLAll2AllManager)
    manager.cpu_group = object()
    manager.support_fault_tolerance = False
    options = manager._make_all2all_kwargs(256, 5120, 8, 416, 52)
    assert options['num_qps_per_rank'] == 52
    assert options['low_latency_mode'] and options['explicitly_destroy']
    assert options['num_rdma_bytes'] >= manager._make_all2all_kwargs(256, 5120, 8, 384, 48)['num_rdma_bytes']


def test_weighted_publication_keeps_all_copies_and_disables_recording(cfg, tmp_path, monkeypatch):
    from hcu_vllm_das import static_lplb_router
    row = list(range(384)) + list(range(32))
    path = tmp_path / 'full.pt'
    torch.save(dict(physical_to_logical_map=torch.tensor([row] * 40),
                    physical_mass=torch.ones(40, 416), ep_size=8), path)
    cfg.additional_config['hcu_static_eplb']['static_probs_path'] = str(path)

    class Layer:
        def __init__(self):
            routed = RoutedExperts.__new__(RoutedExperts)
            torch.nn.Module.__init__(routed)
            routed.moe_config = NS(num_logical_experts=384, num_experts=416)
            routed.local_num_experts = 52
            routed.get_expert_weights = lambda: [torch.zeros(1)]
            self.experts = NS(routed_experts=routed, router=object())
            self.eplb_state = NS()

    layers = [Layer() for _ in range(40)]

    def publish(load, replicas, counts):
        for i, layer in enumerate(layers):
            layer.eplb_state.expert_load_view = load[i]
            layer.eplb_state.logical_to_physical_map = replicas[i]
            layer.eplb_state.logical_replica_count = counts[i]

    model = NS(moe_mlp_layers=layers, moe_layers=layers, num_moe_layers=40,
               num_logical_experts=384, num_physical_experts=416,
               num_redundant_experts=32, set_eplb_state=publish)
    monkeypatch.setattr('vllm.model_executor.models.interfaces.get_mixture_of_experts_model', lambda _: model)
    monkeypatch.setattr('vllm.distributed.get_ep_group', lambda: NS(world_size=8, rank_in_group=3))
    monkeypatch.setattr(runtime, 'resolve_model_key', lambda _: 'DeepseekV41LLMForCausalLM')
    calls = []
    monkeypatch.setattr(static_lplb_router, 'install_weighted_routing',
        lambda router, replicas, cdf, **kw: calls.append((replicas, cdf, kw)))
    plan = runtime.bind_placement(model, cfg, bind_weight_loaders=False)
    assert plan.num_physical_experts == 416
    runtime.install_routing(model, cfg)
    assert len(calls) == 40 and calls[-1][2] == dict(ep_rank=3, layer_index=39)
    for layer in layers:
        state = layer.eplb_state
        assert torch.equal(state.logical_replica_count[:32], torch.full((32,), 2))
        assert torch.equal(state.logical_replica_count[32:], torch.ones(352, dtype=torch.long))
        assert not state.should_record_tensor.item()
    runtime.install_routing(model, cfg)
    assert len(calls) == 40


@pytest.mark.parametrize('rank', [0, 1])
def test_native_channel_fp8_weight_and_scale_fanout(cfg, tmp_path, monkeypatch, rank):
    # Tiny physical placement exercises the actual native FP8 parameter loader;
    # full target geometry is separately required by the admission tests above.
    row = [2, 0, 3, 1, 0, 1]
    path = tmp_path / 'small.pt'
    torch.save(dict(physical_to_logical_map=torch.tensor([row]),
                    physical_mass=torch.tensor([[1., 1., 1., 1., 2., 2.]]),
                    ep_size=2), path)
    artifact = load_static_lplb_artifact(path, expected_shape=(1, 6),
                                       num_logical_experts=4, ep_size=2)
    cfg.additional_config['hcu_static_eplb']['num_redundant_experts'] = 2
    experts = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(experts)
    experts.quant_config = NS(get_name=lambda: 'hcu_dsv41_channel_fp8')
    experts.local_num_experts = 3
    experts.moe_config = NS(num_logical_experts=4, num_experts=6, num_local_experts=3,
        tp_rank=0, is_act_and_mul=True, tp_shard_with_padding=False,
        moe_parallel_config=NS(tp_size=1))
    experts.expert_map_manager = NS(num_fused_shared_experts=0,
        map_global_to_local=lambda e: e - rank * 3 if rank * 3 <= e < (rank + 1) * 3 else -1)
    experts._fused_shared_expert_quantizer = None
    method = HcuDSV41ChannelFP8MoEMethod.__new__(HcuDSV41ChannelFP8MoEMethod)
    method.moe = experts.moe_config
    method.moe_kernel = None
    method.block_quant = False
    method.weight_quant = NS(strategy=QuantizationStrategy.CHANNEL)
    method.static_input_scales = False
    method.input_quant = NS(strategy=QuantizationStrategy.TOKEN)
    experts.quant_method = method
    method.create_weights(experts, 3, 16, 16, torch.bfloat16,
                          weight_loader=experts.weight_loader)
    model = NS(moe_mlp_layers=[NS(experts=NS(routed_experts=experts))],
        num_moe_layers=1, num_redundant_experts=2, num_physical_experts=6,
        num_logical_experts=4)
    monkeypatch.setattr(runtime, 'validate_config', lambda _: True)
    monkeypatch.setattr(runtime, 'load_lplb_artifact', lambda _: artifact)
    monkeypatch.setattr(runtime, 'resolve_model_key', lambda _: 'TinyNativeFP8')
    monkeypatch.setattr('vllm.model_executor.models.interfaces.get_mixture_of_experts_model', lambda _: model)
    runtime.bind_placement(model, cfg)
    first_loader = experts.w13_weight.weight_loader
    runtime.bind_placement(model, cfg)
    assert experts.w13_weight.weight_loader is first_loader
    for logical in range(4):
        for shard in ('w1', 'w3', 'w2'):
            stem = 'w2' if shard == 'w2' else 'w13'
            parameter = getattr(experts, stem + '_weight')
            data = torch.full((16, 16), float(logical + 1)).to(torch.float8_e4m3fn)
            parameter.weight_loader(parameter, data, stem + '_weight', shard, logical)
            parameter = getattr(experts, stem + '_weight_scale')
            parameter.weight_loader(parameter, torch.full((16, 1), float(logical + 1)),
                                    stem + '_weight_scale', shard, logical)
    for local, logical in enumerate(row[rank * 3:(rank + 1) * 3]):
        for stem in ('w13', 'w2'):
            assert torch.all(getattr(experts, stem + '_weight')[local].float() == logical + 1)
            assert torch.all(getattr(experts, stem + '_weight_scale')[local] == logical + 1)
