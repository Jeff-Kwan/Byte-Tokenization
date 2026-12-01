"""The split matches an explicit selected-byte plus full-group policy objective."""
import copy
import json

import pytest
import torch

from model.attention_hierarchy import AttentionHierarchy

pytestmark = [pytest.mark.compile, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA attention")]


@pytest.mark.parametrize("dedup", [False, True])
def test_split_gradients_and_adamw(dedup):
    torch.manual_seed(74)
    reference = AttentionHierarchy((1, 1), dim=32, heads=1, post_depth=1).cuda()
    torch.nn.init.normal_(reference.gates[0][-1].weight, std=.05)
    split = copy.deepcopy(reference)
    split.single_route_ntp = True
    split.deduplicate_routes = dedup
    for model in (reference, split):
        model.compile_byte_objective()
    opts = [torch.optim.AdamW(m.parameters(), lr=1e-3) for m in (reference, split)]
    tokens = torch.randint(256, (2, 137), device="cuda")
    base = torch.rand(2, 8, 137, device="cuda") < .25
    partial = base.clone()
    partial[0] = base[0, [0, 0, 0, 1, 1, 2, 2, 2]]
    partial[1] = base[1, [0, 0, 0, 0, 0, 0, 1, 1]]
    for masks in (partial, base, base[:, :1].expand_as(base), torch.zeros_like(base)):
        results = []
        for model, opt in zip((reference, split), opts):
            opt.zero_grad(set_to_none=True)
            result = model(tokens, 8, actions=(masks,))
            loss = (result["byte_costs"][:, 0].mean() + result["route_loss"]
                    if model is reference else result["loss"])
            loss.backward()
            results.append(result)
        torch.testing.assert_close(results[0]["byte_costs"], results[1]["byte_costs"], atol=2e-5, rtol=2e-4)
        torch.testing.assert_close(results[0]["route_loss"], results[1]["route_loss"], atol=2e-6, rtol=2e-3)
        torch.testing.assert_close(results[0]["logits"][:, :1], results[1]["logits"], atol=2e-5, rtol=2e-4)
        for (name, a), b in zip(reference.named_parameters(), split.parameters()):
            assert (a.grad is None) == (b.grad is None), name
            if a.grad is not None:
                torch.testing.assert_close(a.grad, b.grad, atol=3e-6, rtol=3e-3, msg=lambda message: name + "\n" + message)
        for opt in opts:
            opt.step()
        for (name, a), b in zip(reference.named_parameters(), split.parameters()):
            torch.testing.assert_close(a, b, atol=2e-5, rtol=4e-4, msg=lambda message: name + "\n" + message)
            for key in ("exp_avg", "exp_avg_sq", "step"):
                if key in opts[0].state[a]:
                    torch.testing.assert_close(opts[0].state[a][key], opts[1].state[b][key],
                                               atol=3e-7, rtol=4e-3, msg=lambda message: name + key + "\n" + message)
    split.eval()
    with torch.no_grad():
        evaluated = split(tokens, 8, actions=(base,))
    assert evaluated["logits"].shape[:2] == (2, 8)
