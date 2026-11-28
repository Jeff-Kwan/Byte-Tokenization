import pytest
import torch

from model.conv_unet import ConvUNet


@pytest.mark.parametrize("integration", ["concat", "film"])
def test_conv_unet_aligns_completed_intervals(integration):
    torch.manual_seed(10)
    model = ConvUNet([1, 1, 1, 1, 1], dim=8, kernel_size=3, scale_integration=integration)
    x = torch.randint(256, (1, 10))
    lower = torch.zeros(1, 2, 10, dtype=torch.bool)
    lower[0, 0, [2, 5, 8]] = True
    upper = torch.zeros_like(lower)
    upper[0, 0, 5] = True
    out = model(x, 2, actions=(lower, upper))
    # An upper emission first affects the closing byte's next-byte logits.
    alt = model(x, 2, actions=(lower, torch.zeros_like(upper)))
    torch.testing.assert_close(out["logits"][:, :, :5], alt["logits"][:, :, :5])
    assert not torch.equal(out["logits"][0, 0, 5], alt["logits"][0, 0, 5])
    prefix = model(x[:, :4], 2, actions=(lower[:, :, :4], upper[:, :, :4]))
    torch.testing.assert_close(prefix["logits"], out["logits"][:, :, :4])
    empty = model(x, 2, actions=(torch.zeros_like(lower), torch.zeros_like(upper)))
    torch.testing.assert_close(empty["logits"][:, 1], out["logits"][:, 1])
    out["loss"].backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_film_affine_conditioning_and_missing_context():
    from model.scale_integration import FiLMFusion

    torch.manual_seed(4)
    fusion = FiLMFusion(4)
    fine = torch.randn(1, 1, 5, 4, requires_grad=True)
    coarse = torch.randn(1, 2, 2, 4, requires_grad=True)
    closed = torch.tensor([[[False, True, False, True, False], [False]*5]])
    out = fusion(fine, coarse, closed)
    u = fusion.skip_norm(fine)
    params = fusion.modulation(fusion.coarse_norm(coarse))
    expected = u.expand(1, 2, 5, 4).clone()
    for t, patch in [(1, 0), (2, 0), (3, 1), (4, 1)]:
        scale, shift = params[0, 0, patch].chunk(2)
        expected[0, 0, t] = (1+scale)*u[0, 0, t]+shift
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(fusion(fine, coarse, closed, True), u.expand_as(out))
    empty = fusion(fine, coarse[:, :, :0], torch.zeros_like(closed))
    torch.testing.assert_close(empty, u.expand_as(out))
    out.square().mean().backward()
    assert coarse.grad[0, 0].abs().sum() > 0
    assert torch.count_nonzero(coarse.grad[0, 1]) == 0
    assert fine.grad.isfinite().all()
