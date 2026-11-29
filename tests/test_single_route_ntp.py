"""The split matches an explicit selected-byte plus full-group policy objective."""
import copy
import json

import pytest
import torch

from experiments.backbone_graph import AttentionBackboneGraphs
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


def test_split_bf16_replay_matches_eager():
    torch.manual_seed(17)
    eager = AttentionHierarchy((2, 2), dim=64, heads=2).cuda()
    torch.nn.init.normal_(eager.gates[0][-1].weight, std=.05)
    replay = copy.deepcopy(eager)
    for model in (eager, replay):
        model.single_route_ntp = True
        model.deduplicate_routes = True
        model.compile_byte_objective()
    graphs = AttentionBackboneGraphs(replay, 2, reward_replay=True, routing_replay=True,
                                     coarse_bucket_size=4096, reward_cache=1, bucket_reward_rows=True)
    opts = [torch.optim.AdamW(m.parameters(), lr=1e-3) for m in (eager, replay)]
    tokens = torch.randint(256, (2, 256), device="cuda")
    base = torch.rand(2, 2, 256, device="cuda") < .25
    masks = base[:, torch.arange(8, device="cuda") % 2]
    measurements = []
    dense = torch.rand(2, 2, 256, device="cuda") < .7
    mixed = torch.rand(2, 8, 256, device="cuda") < .25
    mixed[0] = mixed[0, [0, 0, 0, 1, 1, 2, 2, 2]]
    mixed[1] = mixed[1, [0, 0, 0, 0, 0, 0, 1, 1]]
    cases = [masks, dense[:, torch.arange(8, device="cuda") % 2], mixed, masks,
             torch.rand(2, 8, 256, device="cuda") < .25]
    for masks in [case for case in cases for _ in range(4)]:
        replay.load_state_dict(eager.state_dict())
        opts[1].load_state_dict(copy.deepcopy(opts[0].state_dict()))
        results = []
        for model, opt, backbone in zip((eager, replay), opts, (None, graphs)):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(tokens, 8, actions=(masks,), stage_backbone=backbone)
            result["loss"].backward()
            results.append(result)
        torch.testing.assert_close(results[0]["byte_costs"], results[1]["byte_costs"], atol=.02, rtol=.01)
        for a, b in zip(eager.parameters(), replay.parameters()):
            if a.grad is not None:
                torch.testing.assert_close(a.grad, b.grad, atol=2e-4, rtol=2e-2)
        for opt in opts:
            opt.step()
        ga = torch.cat([p.grad.flatten() for p in eager.parameters() if p.grad is not None])
        gb = torch.cat([p.grad.flatten() for p in replay.parameters() if p.grad is not None])
        wa = torch.cat([p.detach().flatten() for p in eager.parameters()])
        wb = torch.cat([p.detach().flatten() for p in replay.parameters()])
        gradient_relative_l2 = ((ga-gb).norm()/ga.norm()).item()
        parameter_max_absolute = (wa-wb).abs().max().item()
        assert gradient_relative_l2 < .02
        assert parameter_max_absolute < .0021
        moments = {}
        for key in ('exp_avg', 'exp_avg_sq'):
            a = torch.cat([opts[0].state[p][key].flatten() for p in eager.parameters() if key in opts[0].state[p]])
            b = torch.cat([opts[1].state[p][key].flatten() for p in replay.parameters() if key in opts[1].state[p]])
            moments[key] = ((a-b).norm()/a.norm()).item()
            assert moments[key] < .04
        measurements.append(dict(gradient_relative_l2=gradient_relative_l2,
                                 parameter_max_absolute=parameter_max_absolute, moments=moments))
    print(json.dumps(dict(bf16_replay_matched_state=measurements)))
    assert all(graphs._graphs[i] for i in (0, 1))
    assert graphs.reward.evictions >= 2
    assert graphs.reward.physical_rows > graphs.reward.logical_rows
    assert len(graphs.reward.shared_inputs) == 1
    assert graphs.routing.graphs
    assert graphs.reward.graphs
    graphs.clear()
