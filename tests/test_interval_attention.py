import pytest
import torch

from model.interval_attention import fused_interval_attention


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fused interval attention requires CUDA")
@pytest.mark.parametrize("native_routes", [1, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_interval_attention_outputs_and_gradients(native_routes, dtype):
    torch.manual_seed(27)
    logits = (torch.randn(2, native_routes, 1030, 17, device="cuda") * 9).to(dtype).requires_grad_()
    values = torch.randn_like(logits, requires_grad=True)
    ends = torch.tensor([[[0, 1, 33, 1029, 1029],
                          [0, 0, 7, 1030, 1030],
                          [0, 3, 3, 21, 900]],
                         [[0, 2, 7, 1030, 1030],
                          [0, 1, 1, 13, 20],
                          [0, 0, 0, 0, 0]]], device="cuda")
    actual = fused_interval_attention(logits, values, ends)
    logits_float, values_float = logits.float(), values.float()
    batches = []
    for batch, routes in enumerate(ends.tolist()):
        rows = []
        for route, offsets in enumerate(routes):
            intervals = []
            for start, stop in zip(offsets[:-1], offsets[1:]):
                weights = logits_float[batch, route % native_routes, start:stop].softmax(0)
                intervals.append((weights * values_float[batch, route % native_routes, start:stop]).sum(0))
            rows.append(torch.stack(intervals))
        batches.append(torch.stack(rows))
    expected = torch.stack(batches)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    grad = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, (logits, values), grad)
    expected_grads = torch.autograd.grad(expected, (logits, values), grad)
    tolerance = 2e-2 if dtype == torch.bfloat16 else 3e-5
    for result, reference in zip(actual_grads, expected_grads):
        torch.testing.assert_close(result, reference, rtol=tolerance, atol=2e-3 if dtype == torch.bfloat16 else tolerance)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fused interval attention requires CUDA")
def test_fused_interval_attention_no_completed_interval():
    logits = torch.randn(2, 1, 7, 4, device="cuda", requires_grad=True)
    values = torch.randn_like(logits, requires_grad=True)
    ends = torch.zeros(2, 3, 1, dtype=torch.long, device="cuda")
    output = fused_interval_attention(logits, values, ends)
    assert output.shape == (2, 3, 0, 4)
    output.sum().backward()
    assert torch.count_nonzero(logits.grad) == torch.count_nonzero(values.grad) == 0
