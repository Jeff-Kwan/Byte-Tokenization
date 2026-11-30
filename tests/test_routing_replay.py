import pytest
import torch

from model.attention_hierarchy import AttentionHierarchy
from experiments.backbone_graph import RoutingGraphs

pytestmark = [pytest.mark.compile, pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA routing')]


def test_routing_replay_matches_gate_gradients_and_adamw():
    torch.manual_seed(92)
    model = AttentionHierarchy((1, 1), dim=32, heads=1, routing_decay=.999).cuda().train()
    replay = RoutingGraphs(model)
    a = torch.nn.Parameter(torch.randn(2, 1, 137, device='cuda'))
    b = torch.nn.Parameter(a.detach().clone())
    opts = [torch.optim.AdamW([p], lr=.001) for p in (a, b)]
    masks = torch.rand(2, 8, 137, device='cuda') < .25
    costs = torch.randn(2, 8, 137, device='cuda')*.1+2
    partial = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2], device='cuda')
    for indices in (torch.arange(8, device='cuda'), partial,
                    torch.zeros(8, device='cuda', dtype=torch.long), partial):
        actions = masks[:, indices]
        values = costs[:, indices].detach().requires_grad_()
        eligible = torch.ones_like(actions)
        losses = []
        for p, opt, fn in zip((a, b), opts, (model._routing_objective, replay)):
            opt.zero_grad(set_to_none=True)
            loss = fn(values, [(p.expand_as(actions), actions, eligible)])
            loss.backward()
            losses.append(loss)
        assert values.grad is None
        torch.testing.assert_close(losses[0], losses[1], atol=2e-6, rtol=2e-4)
        torch.testing.assert_close(a.grad, b.grad, atol=2e-6, rtol=2e-3)
        for opt in opts:
            opt.step()
        torch.testing.assert_close(a, b, atol=2e-5, rtol=4e-4)
        for key in ('step', 'exp_avg', 'exp_avg_sq'):
            torch.testing.assert_close(opts[0].state[a][key], opts[1].state[b][key], atol=3e-7, rtol=4e-3)

    assert replay.graphs
    torch.cuda.synchronize()
    replay.graphs.clear()


def test_reward_graph_budget_rejects_oversized_pool():
    from experiments.backbone_graph import RewardGraphs
    torch.manual_seed(39)
    model = AttentionHierarchy((1, 1), dim=32, heads=1).cuda().train()
    tokens = torch.randint(256, (2, 128), device='cuda')
    masks = torch.rand(3, 128, device='cuda') < .25
    rows = torch.tensor([0, 1, 0], device='cuda')
    replay = RewardGraphs(model, 2, coarse_bucket_size=128, bucket_rows=True, cache_gib=1e-6)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        fine = model.stages[0](model.embedding(tokens))[:, None]
        prepared = model.pooling[0].prepare(fine)
        expected = model._packed_route_objective(tokens, fine, rows, masks,
                                                 lambda i, x: model.stages[i](x), False,
                                                 prepared=prepared)[1]
        for _ in range(10):
            actual = replay(tokens, fine, rows, masks, False, prepared, max_rows=14)
            torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-3)
    assert not replay.graphs
    assert not replay.pool_bytes
    assert not replay.shared_inputs
    assert replay.too_large
    assert replay.captures == 1
    # This key can return after cooldown if memory constraints change.
    replay.byte_budget=2**30
    replay.calls+=64
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        actual=replay(tokens,fine,rows,masks,False,prepared,max_rows=14)
    torch.testing.assert_close(actual,expected,atol=2e-4,rtol=2e-3)
    assert replay.captures==2 and replay.graphs


def test_reward_budget_protects_frequent_shapes():
    from experiments.backbone_graph import RewardGraphs
    replay = RewardGraphs(torch.nn.Linear(1, 1).cuda(), 16, bucket_rows=True, cache_gib=1.)
    common, candidate = ('common',), ('rare',)
    replay.graphs[common] = None
    replay.pool_bytes[common] = int(.8 * 2**30)
    replay.pool_shapes[common] = (56, 8192)
    replay.recent.extend([common] * 8 + [candidate] * 2)
    assert not replay._reserve_for(56, 8192, candidate)
    assert list(replay.graphs) == [common]
    assert replay.admission_rejections == 1
