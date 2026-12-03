from copy import deepcopy

import pytest
import torch

from model.runtime.region_graph import capture_region
from experiments.tools.microbatch import backward_microbatch


class ReplayedStage(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.stages = torch.nn.ModuleList([torch.nn.Linear(8, 8)])
        self.unused = torch.nn.Parameter(torch.ones(3))

    @property
    def stem(self):
        return self.stages[0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires a GPU")
@pytest.mark.slow
def test_microbatch_replay_preserves_gradients_and_optimizer_updates():
    torch.manual_seed(19)
    model = ReplayedStage().cuda()
    reference = deepcopy(model)
    sample=torch.zeros(4,16,8,device='cuda',requires_grad=True)
    cache = capture_region(model.stem,(sample,))
    parts = (torch.randn(4, 16, 8, device="cuda"),
             torch.randn(4, 16, 8, device="cuda") * 3 + 2)
    for _ in range(2):
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = cache(parts[0].clone().requires_grad_())
        output.square().mean().backward()

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=3e-4)
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        reference_optimizer.zero_grad(set_to_none=True)
        for index, part in enumerate(parts):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                expected = reference.stem(part).square().mean()
            (expected / 2).backward()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                actual = cache(part.clone().requires_grad_()).square().mean()
            if index:
                # A subsequent graph forward must not overwrite accumulated gradients.
                torch.testing.assert_close(model.stem.weight.grad, first_gradient, rtol=0, atol=0)
            backward_microbatch(actual, model, weight=.5, more_microbatches=index == 0)
            if not index:
                first_gradient = model.stem.weight.grad.clone()
        for parameter, expected_parameter in zip(model.parameters(), reference.parameters(), strict=True):
            if parameter.grad is None:
                assert expected_parameter.grad is None
            else:
                torch.testing.assert_close(parameter.grad, expected_parameter.grad, rtol=0, atol=0)
        assert model.unused.grad is None
        optimizer.step()
        reference_optimizer.step()
        for parameter, expected_parameter in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(parameter, expected_parameter, rtol=0, atol=0)
        torch.testing.assert_close(model.unused, torch.ones_like(model.unused), rtol=0, atol=0)
    torch.cuda.synchronize()
