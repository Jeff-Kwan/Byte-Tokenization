import pytest
import torch
from torch.nn import functional as F

from model.causal_conv import CausalConv1d, CausalConvBlock


def direct_conv(x, layer):
    # Independent time-domain sum, with out-of-range input positions omitted.
    k = layer.kernel_size[0]
    return torch.stack([
        layer.bias + sum(F.linear(x[:, t-lag], layer.weight[:, :, k-1-lag])
                         for lag in range(min(k, t+1)))
        for t in range(x.size(1))
    ], dim=1)


@pytest.mark.parametrize("k", [1, 3, 7])
def test_causal_conv(k):
    torch.manual_seed(8)
    x = torch.randn(2, 5, 3, dtype=torch.double, requires_grad=True)
    layer = CausalConv1d(3, k).double()
    actual, expected = layer(x), direct_conv(x, layer)
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(expected)
    params = (x, *layer.parameters())
    for a, b in zip(torch.autograd.grad(actual, params, grad), torch.autograd.grad(expected, params, grad)):
        torch.testing.assert_close(a, b)


def test_causal_residual_block():
    torch.manual_seed(9)
    block = CausalConvBlock(3, 3).double()
    x = torch.randn(2, 9, 3, dtype=torch.double, requires_grad=True)
    normalized = x * (x.square().mean(-1, keepdim=True) + block.norm.eps).rsqrt() * block.norm.weight
    projected = block.in_proj(normalized)
    dw = block.depthwise
    assert dw.groups == 3 and dw.weight.shape == (3, 1, 3)
    padded = F.pad(projected, (0, 0, 2, 0))
    filtered = dw.bias + sum(padded[:, i:i+9] * dw.weight[:, 0, i] for i in range(3))
    expected = x + block.out_proj(F.silu(filtered))
    actual = block(x)
    torch.testing.assert_close(actual, expected)
    grad, = torch.autograd.grad(actual[:, 5].sum(), x)
    assert grad[:, :3].count_nonzero() == 0  # One width-three temporal filter.
    assert grad[:, 6:].count_nonzero() == 0
