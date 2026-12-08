# SPDX-License-Identifier: Apache-2.0
"""FP8 handoff and native DSpark numerical/capture regression checks."""
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip,
                                reason='Requires a HIP GPU')


@pytest.fixture
def native_config(monkeypatch):
    from vllm import ir
    from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
    from vllm.plugins import load_general_plugins
    from vllm.platforms import current_platform

    if torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] != 'gfx938':
        pytest.skip('Requires gfx938')
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '1')
    load_general_plugins()
    current_platform.import_ir_kernels()
    with set_current_vllm_config(VllmConfig(
            compilation_config=CompilationConfig(mode=0, custom_ops=['all']))), \
            ir.ops.rms_norm.set_priority(['vllm_c']):
        yield


@pytest.mark.parametrize('rows', [1, 30, 48, 64])
@pytest.mark.parametrize('lightop', [False, True])
def test_rms_handoff_reaches_real_ct_gemm_and_replays(native_config, rows, lightop, monkeypatch):
    from hcu_adapter import rms_fp8_scope as scope
    from hcu_vllm_das.adapter_api import adapter_module
    from hcu_vllm_das.rms_norm import HcuRMSNorm
    from hcu_vllm_das.rms_token_fp8 import PairedAttentionFP8RMSNorm, install_owned_decoder
    from hcu_vllm_das.moe.shared_act_quant import _quant_contract
    from vllm.model_executor.kernels.linear.scaled_mm.ScaledMMLinearKernel import FP8ScaledMMLinearLayerConfig
    from vllm.model_executor.kernels.linear.scaled_mm.triton import TritonFP8ScaledMMLinearKernel
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_fp8 import CompressedTensorsW8A8Fp8
    from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8DynamicTokenSym, kFp8StaticChannelSym

    if lightop:
        from hcu_adapter.bridges import vllm_input_quant_lightop as bridge
        from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
        monkeypatch.setenv('HCU_LIGHTOP_PER_TOKEN_FP8', '1')
        monkeypatch.setenv('HCU_LIGHTOP_PER_TOKEN_FP8_GRAPH', '1')
        monkeypatch.setattr(QuantFP8, 'forward_cuda', QuantFP8.forward_cuda)
        monkeypatch.setattr(QuantFP8, bridge._MARKER, False, raising=False)
        assert bridge.install()

    k, n = 5120, 1024
    config = FP8ScaledMMLinearLayerConfig(
        weight_quant_key=kFp8StaticChannelSym, activation_quant_key=kFp8DynamicTokenSym,
        weight_shape=(n, k), input_dtype=torch.bfloat16, out_dtype=torch.bfloat16)
    projection = torch.nn.Module()
    projection.weight = torch.nn.Parameter(
        torch.randn(n, k, device='cuda').to(torch.float8_e4m3fn).T, requires_grad=False)
    projection.weight_scale = torch.full((n, 1), 0.02, device='cuda')
    projection.scheme = object.__new__(CompressedTensorsW8A8Fp8)
    projection.scheme.fp8_linear = TritonFP8ScaledMMLinearKernel(
        config, ('weight', 'weight_scale', 'input_scale', 'input_scale_ub'))
    method_type = adapter_module('channel_fp8_empty_linear').HcuDSV41ChannelFP8LinearMethod
    projection.quant_method = object.__new__(method_type)
    original = HcuRMSNorm(k, 1e-5, dtype=torch.bfloat16).cuda()
    original.weight.requires_grad_(False)
    original.weight.data.normal_()
    decoder = NS(attn_norm=original, attn=NS(fused_wqa_wkv=projection),
                 use_sequence_parallel=False, fuse_seam_norm=False, mono=None)
    assert _quant_contract(projection.scheme.fp8_linear) is not None
    from vllm import ir, envs
    from vllm.config import get_current_vllm_config
    from hcu_vllm_das.environment import rms_norm_enabled
    assert install_owned_decoder(decoder), repr(dict(
        norm_type=type(original), norm_weight=(original.weight.device, original.weight.dtype),
        has_weight=original.has_weight, pass_weight=original.pass_weight,
        variance_size=original.variance_size_override, rms=rms_norm_enabled(),
        batch_invariant=envs.VLLM_BATCH_INVARIANT, priority=ir.ops.rms_norm.get_priority(),
        compilation=get_current_vllm_config().compilation_config.mode,
        method=type(projection.quant_method), scheme=type(projection.scheme),
        quant_key=projection.scheme.fp8_linear.config.activation_quant_key,
        contract=_quant_contract(projection.scheme.fp8_linear)))
    assert type(decoder.attn_norm) is PairedAttentionFP8RMSNorm
    x = torch.randn(rows, k, device='cuda', dtype=torch.bfloat16)

    def baseline():
        return projection.quant_method.apply(projection, original(x))

    def candidate():
        with scope.attention_norm_scope():
            y = decoder.attn_norm(x)
            assert scope.lookup(y, projection) is not None
            return projection.quant_method.apply(projection, y)

    with torch.inference_mode():
        expected, actual = baseline(), candidate()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert decoder.attn_norm._qualified is not False
        assert scope.lookup(x, projection) is None
        if rows == 1 and not lightop:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as ref_profile:
                baseline()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as new_profile:
                candidate()
            assert any('dynamic_per_token_scaled_fp8_quant' in event.key
                       for event in ref_profile.key_averages())
            assert not any('dynamic_per_token_scaled_fp8_quant' in event.key
                           for event in new_profile.key_averages())
        g_ref, g_new = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_ref):
            ref_out = baseline()
        with torch.cuda.graph(g_new):
            new_out = candidate()
        for magnitude in (0., 1e-6, 8.):
            x.normal_().mul_(magnitude)
            g_ref.replay()
            g_new.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(new_out, ref_out, rtol=0, atol=0)
        # A normal native input retains quantization, and hooks prevent handoff.
        with scope.attention_norm_scope():
            y = decoder.attn_norm(x)
            assert scope.lookup(y.clone(), projection) is None
        old = decoder.attn_norm._qualified
        original.weight.add_(0.01)
        candidate()
        assert decoder.attn_norm._qualified != old
        hook = projection.register_forward_pre_hook(lambda *args: None)
        with scope.attention_norm_scope():
            y = decoder.attn_norm(x)
            assert scope.lookup(y, projection) is None
        hook.remove()
        quant_hook = projection.scheme.fp8_linear.quant_fp8.register_forward_pre_hook(lambda *args: None)
        with scope.attention_norm_scope():
            y = decoder.attn_norm(x)
            assert scope.lookup(y, projection) is None
        quant_hook.remove()
        for larger in (96, 256):
            large_x = torch.randn(larger, k, device='cuda', dtype=torch.bfloat16)
            with scope.attention_norm_scope():
                y = decoder.attn_norm(large_x)
                assert scope.lookup(y, projection) is None
                torch.testing.assert_close(y, original(large_x), rtol=0, atol=0)
        monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '0')
        with scope.attention_norm_scope():
            y = decoder.attn_norm(x)
            assert scope.lookup(y, projection) is None


def test_inference_weight_without_version_uses_native_fallback(native_config):
    from hcu_adapter import rms_fp8_scope as scope
    from hcu_vllm_das.rms_norm import HcuRMSNorm
    from hcu_vllm_das.rms_token_fp8 import PairedAttentionFP8RMSNorm

    projection = torch.nn.Module()
    with torch.inference_mode():
        original = HcuRMSNorm(5120, 1e-5, dtype=torch.bfloat16).cuda()
        paired = PairedAttentionFP8RMSNorm(original, projection, ('upstream', False), None)
        assert paired._witness() is None
        x = torch.randn(8, 5120, dtype=torch.bfloat16, device='cuda')
        with scope.attention_norm_scope():
            actual = paired(x)
            assert scope.lookup(actual, projection) is None
        torch.testing.assert_close(actual, original(x), rtol=0, atol=0)


@pytest.mark.parametrize('rows', [1, 30, 48, 192])
@torch.inference_mode()
def test_final_post_uses_native_oracle_and_graph_replay(native_config, rows):
    from hcu_vllm_das import dspark_post
    from vllm.models.deepseek_v41.amd import dspark as native

    original = native.mhc_post_torch
    model_class, _, anchors = dspark_post.implementation()
    assert native.mhc_post_torch is original
    assert all(getattr(owner, name) is function for owner, name, function in anchors)
    fused = model_class.forward.__globals__['mhc_post_torch']
    args = [torch.randn(rows, 5120, device='cuda', dtype=torch.bfloat16),
            torch.randn(rows, 4, 5120, device='cuda', dtype=torch.bfloat16),
            torch.randn(rows, 4, 1, device='cuda'), torch.randn(rows, 4, 4, device='cuda')]
    torch.testing.assert_close(fused(*args), original(*args), rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = fused(*args)
    for _ in range(3):
        for tensor in args:
            tensor.normal_()
        graph.replay()
        torch.testing.assert_close(actual, original(*args), rtol=0, atol=0)


@pytest.fixture(scope='module')
def markov_weights():
    # Optional real checkpoint check; the ordinary suite uses seeded BF16 weights.
    root = os.environ.get('HCU_TEST_FP8_MODEL')
    if root:
        import json
        from safetensors import safe_open
        index = json.loads((Path(root) / 'model.safetensors.index.json').read_text())['weight_map']
        names = ['mtp.2.markov_head.embed.weight', 'mtp.2.markov_head.head.weight']
        result = []
        for name in names:
            with safe_open(Path(root) / index[name], framework='pt', device='cpu') as handle:
                result.append(handle.get_tensor(name).cuda())
        return result
    gen = torch.Generator(device='cuda').manual_seed(8127)
    return [torch.randn(129280, 256, device='cuda', dtype=torch.bfloat16,
                        generator=gen).mul_(0.01) for _ in range(2)]


@pytest.mark.parametrize('requests', [1, 8, 32, 64])
@torch.inference_mode()
def test_greedy_matches_native_loop_with_loaded_fp8_model_head(
        native_config, markov_weights, requests):
    from hcu_vllm_das import dspark_greedy_admission as admission
    from hcu_vllm_das.models.dsv41_dspark import HcuDSparkDeepseekV41ForCausalLM
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    from vllm.model_executor.models.qwen3_dspark import DSparkMarkovHead
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    w1, w2 = markov_weights
    head = DSparkMarkovHead.__new__(DSparkMarkovHead)
    torch.nn.Module.__init__(head)
    head.markov_w1 = torch.nn.Embedding.from_pretrained(w1)
    head.markov_w2 = torch.nn.Module()
    head.markov_w2.weight = torch.nn.Parameter(w2, requires_grad=False)
    head.markov_w2.tp_size = 1
    head.markov_w2.quant_method = UnquantizedEmbeddingMethod()
    processor = LogitsProcessor.__new__(LogitsProcessor)
    torch.nn.Module.__init__(processor)
    processor.vocab_size = processor.org_vocab_size = 129280
    processor.head_dtype = processor.soft_cap = None
    processor.scale, processor.logits_as_input = 1., False
    model = HcuDSparkDeepseekV41ForCausalLM.__new__(HcuDSparkDeepseekV41ForCausalLM)
    torch.nn.Module.__init__(model)
    model.model = torch.nn.Module()
    model.model.markov_head = head
    model.logits_processor = processor
    model._hcu_markov_pointwise = True
    spec = DSparkSpeculator.__new__(DSparkSpeculator)
    spec.model = model
    spec.num_speculative_steps = steps = 5
    spec.draft_logits = spec.draft_watermarker = spec._draft_topk = None
    spec._d2t_scatter_index = spec.acceptance_estimator = None
    spec.use_confidence_head = False
    spec._step_cols = torch.arange(steps, device='cuda')
    spec.input_buffers = NS(input_ids=torch.randint(129280, (requests,), device='cuda'))
    spec._anchor_idx = torch.arange(requests, device='cuda')
    n = requests * steps
    spec.sample_indices = torch.arange(n, device='cuda')
    spec.sample_idx_mapping = spec.sample_indices // steps
    spec.sample_pos = torch.ones(n, device='cuda', dtype=torch.int64)
    spec.draft_tokens = torch.full((requests + 1, steps), -1, device='cuda', dtype=torch.int64)
    hidden = torch.empty(n, 5120, device='cuda', dtype=torch.bfloat16)
    base = torch.randn(n, 129280, device='cuda', dtype=torch.bfloat16)
    model.compute_draft_logits = lambda _: base
    assert admission.qualify_markov(model, spec)
    assert admission.supported(model, spec, requests, hidden)
    # Native loop is the independent oracle. Disable only the candidate hook.
    model.sample_sequential = None
    DSparkSpeculator._sample_sequential(spec, requests, hidden)
    expected = spec.draft_tokens.clone()
    spec.draft_tokens.fill_(-1)
    assert admission.sample_sequential(model, spec, requests, hidden)
    assert torch.equal(spec.draft_tokens, expected)
    assert (spec.draft_tokens[requests:] == -1).all()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert admission.sample_sequential(model, spec, requests, hidden)
    for _ in range(3):
        base.normal_()
        spec.input_buffers.input_ids.random_(129280)
        DSparkSpeculator._sample_sequential(spec, requests, hidden)
        expected.copy_(spec.draft_tokens)
        spec.draft_tokens.fill_(-1)
        graph.replay()
        assert torch.equal(spec.draft_tokens, expected)
    spec.draft_logits = torch.empty(1, device='cuda')
    spec.draft_tokens.fill_(-1)
    assert not admission.sample_sequential(model, spec, requests, hidden)
    assert (spec.draft_tokens == -1).all()
