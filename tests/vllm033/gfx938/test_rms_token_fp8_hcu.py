import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip,
                                reason='Requires a HIP GPU')


@pytest.fixture(scope='module')
def fused():
    props = torch.cuda.get_device_properties(0)
    if props.gcnArchName.split(':')[0] != 'gfx938':
        pytest.skip('Requires gfx938')
    from hcu_adapter.kernels.rms_token_fp8_cpp import module
    return module().apply


@pytest.mark.parametrize('rows', [1, 8, 24, 30, 32, 40, 48, 64, 192, 256, 384])
@pytest.mark.parametrize('lightop', [False, True])
@torch.inference_mode()
def test_native_rms_and_selected_token_quantizer_are_bitwise(fused, rows, lightop):
    from vllm import _custom_ops as ops
    x = torch.randn((rows, 5120), device='cuda', dtype=torch.bfloat16)
    weight = torch.randn((5120,), device='cuda', dtype=torch.bfloat16)
    expected = torch.empty_like(x)
    ops.rms_norm(expected, x, weight, 1e-5)
    if lightop:
        from lightop.quant import per_token_quant_fp8
        q, scale = per_token_quant_fp8(expected)
    else:
        q, scale = ops.scaled_fp8_quant(expected, use_per_token_if_dynamic=True)
    actual, codes, scales = fused(x, weight, 1e-5, lightop)
    for a, b in [(actual, expected), (codes, q), (scales, scale)]:
        assert a.shape == b.shape and a.dtype == b.dtype
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@pytest.mark.parametrize('lightop', [False, True])
@pytest.mark.parametrize('value', [0., 1e-12, float('nan'), float('inf')])
@torch.inference_mode()
def test_zero_tiny_and_nonfinite_preserve_the_selected_contract(fused, lightop, value):
    from vllm import _custom_ops as ops
    x = torch.full((8, 5120), value, dtype=torch.bfloat16, device='cuda')
    weight = torch.ones((5120,), dtype=torch.bfloat16, device='cuda')
    expected = torch.empty_like(x)
    ops.rms_norm(expected, x, weight, 1e-5)
    if lightop:
        from lightop.quant import per_token_quant_fp8
        q, scale = per_token_quant_fp8(expected)
    else:
        q, scale = ops.scaled_fp8_quant(expected, use_per_token_if_dynamic=True)
    actual, codes, scales = fused(x, weight, 1e-5, lightop)
    for a, b in [(actual, expected), (codes, q), (scales, scale)]:
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
