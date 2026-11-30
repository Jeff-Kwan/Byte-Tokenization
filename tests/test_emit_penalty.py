import torch
from model.attention_hierarchy import AttentionHierarchy


def test_squared_mean_penalty_gradient():
    m = AttentionHierarchy((1, 1), dim=8, lambda_emit=.1,
                           emit_penalty_power=2, lambda_route=0, efficiency_normalization="mean",
                           lambda_count_advantage=0, count_standardized_advantage=False)
    z = torch.tensor([[[-2., 0., 1., 3.]]], requires_grad=True)
    a = torch.zeros(1, 5, 4, dtype=torch.bool)
    mask = torch.ones_like(a)
    mask[..., -1] = False
    costs = torch.zeros_like(a, dtype=torch.float)
    result = m._result([], None, [(z.expand_as(a), a, mask)], byte_objective=(None, costs))
    expected = .1 * z.sigmoid()[..., :3].mean().square()
    torch.testing.assert_close(result['loss'], expected)
    torch.testing.assert_close(torch.autograd.grad(result['loss'], z)[0],
                               torch.autograd.grad(expected, z)[0])


def test_confidence_penalty_and_gradient():
    m = AttentionHierarchy((1, 1), dim=8, lambda_emit=.1, emit_penalty_power=2,
                           lambda_gate_confidence=1., gate_confidence_bound=4.,
                           lambda_route=0, efficiency_normalization='mean',
                           lambda_count_advantage=0, count_standardized_advantage=False)
    z = torch.tensor([[[-6., -4., 0., 4., 7., 20.]]], requires_grad=True)
    a = torch.zeros(1, 5, 6, dtype=torch.bool)
    mask = torch.ones_like(a); mask[..., -1] = False
    costs = torch.zeros_like(a, dtype=torch.float)
    result = m._result([], None, [(z.expand_as(a), a, mask)], byte_objective=(None, costs))
    expected = .1 * z[..., :5].sigmoid().mean().square() + (z[..., :5].abs()-4).relu().square().mean()
    torch.testing.assert_close(result['loss'], expected)
    torch.testing.assert_close(torch.autograd.grad(result['loss'], z)[0], torch.autograd.grad(expected, z)[0])


def test_confidence_result_replay():
    import pytest
    if not torch.cuda.is_available(): pytest.skip('CUDA replay')
    from experiments.region_graph import ResultGraphs
    m = AttentionHierarchy((1, 1), dim=8, lambda_emit=.1, emit_penalty_power=2,
                           lambda_gate_confidence=1., gate_confidence_bound=4.,
                           efficiency_normalization='mean', lambda_count_advantage=0,
                           count_standardized_advantage=False).cuda()
    graph = ResultGraphs(m)
    z = torch.linspace(-8, 8, 128, device='cuda').reshape(1,1,128).requires_grad_()
    a = torch.rand(1,5,128,device='cuda') < .5
    mask = torch.ones_like(a); mask[..., -1] = False
    costs = torch.rand(1,5,128,device='cuda')
    selected = costs[:,:1].clone().requires_grad_()
    try:
        for _ in range(3):
            policies = [(z.expand_as(a), a, mask)]
            eager = m._result([],None,policies,byte_objective=(None,costs),byte_loss=selected.mean())
            with torch.autocast('cuda', dtype=torch.bfloat16):
                replay = graph(costs.new_empty(0),selected,costs,policies,False)
            torch.testing.assert_close(eager['loss'],replay['loss'])
            torch.testing.assert_close(torch.autograd.grad(eager['loss'],z)[0],torch.autograd.grad(replay['loss'],z)[0],atol=1e-6,rtol=1e-4)
        assert graph.hits >= 1
    finally: graph.clear()
