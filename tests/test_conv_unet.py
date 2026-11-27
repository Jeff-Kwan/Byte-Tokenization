import torch

from model.conv_unet import ConvUNet


def test_conv_unet_aligns_completed_intervals():
    torch.manual_seed(10)
    model = ConvUNet([1, 1, 1, 1, 1], dim=8, kernel_size=3)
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
