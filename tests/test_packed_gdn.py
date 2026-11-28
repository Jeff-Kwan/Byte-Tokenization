from copy import deepcopy

import pytest
import torch

from model.gdn import make_scale
from model.packed_gdn import packed_gdn


@pytest.mark.skipif(not torch.cuda.is_available(), reason="upstream GDN requires CUDA")
def test_packed_gdn_preserves_boundaries_and_gradients():
    torch.manual_seed(29)
    reference = make_scale(64, 32, 2, continuous=True).cuda().train()
    actual_model = deepcopy(reference)
    lengths = torch.tensor([129, 0, 71], device="cuda")
    x = torch.randn(3, 129, 64, device="cuda", requires_grad=True)
    y = x.detach().clone().requires_grad_()
    valid = torch.arange(129, device="cuda")[None] < lengths[:, None]
    gradient = torch.randn_like(x) * valid[..., None]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected = reference(inputs_embeds=x).last_hidden_state
        actual = packed_gdn(actual_model, y, lengths, pad_to_multiple=256)
    torch.testing.assert_close(actual[valid], expected[valid], rtol=1e-2, atol=3e-3)
    assert torch.count_nonzero(actual[~valid]) == 0
    expected.backward(gradient)
    actual.backward(gradient)
    torch.testing.assert_close(y.grad, x.grad, rtol=2e-2, atol=5e-3)
    for parameter, other in zip(actual_model.parameters(), reference.parameters(), strict=True):
        if other.grad is None:
            assert parameter.grad is None
        else:
            difference = (parameter.grad.float() - other.grad.float()).norm()
            assert difference <= .015 * other.grad.float().norm() + 1e-4
    # With no padding to remove, reuse exactly the ordinary dense upstream call.
    with torch.autocast("cuda", dtype=torch.bfloat16):
        dense = packed_gdn(actual_model, y, lengths.new_full((3,), y.size(1)))
    torch.testing.assert_close(dense, expected, rtol=0, atol=0)
    # An all-empty group invokes no recurrent state and still has zero input gradients.
    empty = torch.randn(3, 2, 64, device="cuda", requires_grad=True)
    out = packed_gdn(actual_model, empty, lengths.new_zeros(3))
    out.sum().backward()
    torch.testing.assert_close(out, torch.zeros_like(out), rtol=0, atol=0)
    torch.testing.assert_close(empty.grad, torch.zeros_like(empty), rtol=0, atol=0)
