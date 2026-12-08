from types import SimpleNamespace as NS

import pytest

from hcu_vllm_das import dspark_agrs, dspark_graph, dspark_greedy_admission, dspark_post


def config(kind='channel_fp8'):
    hf = NS(model_type='deepseek_v41', hidden_size=5120, hc_mult=4)
    return NS(_test_kind=kind, _test_owned=False, quant_config=object(),
              additional_config={}, model_config=NS(hf_config=hf, hf_text_config=hf),
              speculative_config=NS(method='dspark', target_parallel_config=None),
              parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1,
                  prefill_context_parallel_size=1, decode_context_parallel_size=1,
                  data_parallel_size=8, enable_expert_parallel=True,
                  all2all_backend='deepep_low_latency'))


@pytest.fixture(autouse=True)
def owned_kinds(monkeypatch):
    monkeypatch.setattr(dspark_agrs, '_owned_quant_kind', lambda cfg: cfg._test_kind)
    monkeypatch.setattr(dspark_agrs, 'is_owned_draft', lambda cfg: cfg._test_owned)
    monkeypatch.setattr(dspark_agrs, 'draft_config', lambda cfg: cfg)
    monkeypatch.setattr(dspark_post, '_implementation_if_supported', lambda: object())
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '1')


@pytest.mark.parametrize('kind', ['ct_w4a8', 'channel_fp8'])
def test_post_qualifies_both_owned_quantizers(kind):
    assert dspark_post.requested(config(kind))


def test_private_fp8_agrs_constructor_uses_the_same_post():
    cfg = config()
    cfg._test_owned = True
    cfg.parallel_config.all2all_backend = 'allgather_reducescatter'
    assert dspark_post.requested(cfg)


@pytest.mark.parametrize('field,value', [('hidden_size', 4096), ('hc_mult', 2)])
def test_unsupported_post_shapes_remain_native(field, value):
    cfg = config()
    setattr(cfg.model_config.hf_text_config, field, value)
    assert not dspark_post.requested(cfg)
    cfg.additional_config[dspark_post.KEY] = True
    with pytest.raises(ValueError, match='H5120/HC4'):
        dspark_post.requested(cfg)


def test_post_missing_native_provider_remains_native(monkeypatch):
    monkeypatch.setattr(dspark_post, '_implementation_if_supported', lambda: None)
    assert not dspark_post.requested(config())


@pytest.mark.parametrize('off', ['0', 'false', 'off', 'no'])
def test_fp8_master_rollback_disables_post_and_greedy(monkeypatch, off):
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', off)
    cfg = config()
    assert not dspark_post.requested(cfg)
    assert not dspark_greedy_admission.requested(cfg, native_ll=False, int8_head=False)


def test_fp8_sampling_does_not_change_its_transport():
    cfg = config()
    assert dspark_greedy_admission.requested(cfg, native_ll=False, int8_head=False)
    assert cfg.parallel_config.all2all_backend == 'deepep_low_latency'
    assert cfg.additional_config == {}


@pytest.mark.parametrize('field,value', [('tensor_parallel_size', 2),
    ('prefill_context_parallel_size', 4), ('data_parallel_size', 1),
    ('enable_expert_parallel', False)])
def test_fp8_sampling_rejects_other_topologies(field, value):
    cfg = config()
    setattr(cfg.parallel_config, field, value)
    assert not dspark_greedy_admission.requested(cfg, native_ll=False, int8_head=False)


def test_other_quantizers_and_int8_heads_keep_existing_sampling():
    assert not dspark_greedy_admission.requested(config(None), native_ll=False, int8_head=False)
    assert not dspark_greedy_admission.requested(config(), native_ll=False, int8_head=True)
    assert not dspark_greedy_admission.requested(config('ct_w4a8'), native_ll=False, int8_head=False)
    assert dspark_greedy_admission.requested(config('ct_w4a8'), native_ll=True, int8_head=False)


def test_older_adapter_without_the_optional_handoff_stays_native(monkeypatch):
    from hcu_vllm_das import rms_token_fp8
    monkeypatch.setattr(rms_token_fp8, 'scope', None)
    assert not rms_token_fp8.install_owned_decoder(object())


def test_pcp_early_return_initializes_both_norm_flags(monkeypatch):
    import torch
    from hcu_vllm_das.models import v41_pcp as models
    monkeypatch.setattr(models, 'validate_config', lambda _: True)
    monkeypatch.setattr(models, '_FP4_PCP_DECODER_INIT',
                        lambda self, *a, **kw: torch.nn.Module.__init__(self))
    marker = object()
    monkeypatch.setattr(models.native.DeepseekV4DecoderLayer, 'forward', lambda *a, **kw: marker)
    monkeypatch.setattr(models.native.DeepseekV4DecoderLayer, 'write_kv', lambda *a, **kw: marker)
    decoder = object.__new__(models.HcuV41Fp4DecoderLayer)
    cfg = NS(parallel_config=NS(prefill_context_parallel_size=8))
    models.HcuV41Fp4DecoderLayer.__init__(decoder, cfg)
    assert not decoder._hcu_paired_attention_norm
    assert not decoder._hcu_paired_attention_norm_fp8
    assert decoder.forward() is marker
    assert decoder.write_kv() is marker
