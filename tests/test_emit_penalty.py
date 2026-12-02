import torch
from model.attention_hierarchy import AttentionHierarchy
from model.routed import RoutedByteModel


def objective(logits, eligible, *, power=2, extra=(), levels=None):
    model = RoutedByteModel()
    model.lambda_byte = 1.
    model.lambda_route = 0.
    model.lambda_emit = .1
    model.emit_penalty_power = power
    model.lambda_emit_levels = levels
    actions = torch.zeros_like(eligible)
    costs = torch.zeros_like(eligible, dtype=logits.dtype)
    return model._result([], None, [(logits, actions, eligible), *extra],
                         byte_objective=(None, costs), skip_routing=True)['loss']


def test_squared_penalty_weights_windows_equally_and_localizes_gradients():
    probability = torch.tensor([.1, .9], dtype=torch.float64)
    logits = probability.logit()[:, None, None].expand(2, 2, 3).clone().requires_grad_()
    eligible = torch.ones_like(logits, dtype=torch.bool)
    eligible[0] = False
    eligible[0, 0, 0] = True  # Unequal opportunities must not reweight windows.
    loss = objective(logits, eligible)
    torch.testing.assert_close(loss, .1 * probability.square().mean())
    gradient = torch.autograd.grad(loss, logits)[0]
    count = eligible.sum((-2, -1))
    expected = (.1 * probability / count)[:, None, None] * logits.sigmoid() * (1-logits.sigmoid()) * eligible
    torch.testing.assert_close(gradient, expected)
    # Changing the OTHER window leaves this window's gradient unchanged.
    changed = logits.detach().clone()
    changed[1] = torch.tensor(.2, dtype=changed.dtype).logit()
    changed.requires_grad_()
    got = torch.autograd.grad(objective(changed, eligible), changed)[0]
    torch.testing.assert_close(got[0], gradient[0])


def test_squared_penalty_empty_window_is_connected_zero_and_batch_permutation():
    logits = torch.randn(3, 2, 4, dtype=torch.float64, requires_grad=True)
    eligible = torch.ones_like(logits, dtype=torch.bool)
    eligible[1] = False
    loss = objective(logits, eligible)
    expected = .1 * (logits.sigmoid()*eligible).sum((-2,-1)).div(eligible.sum((-2,-1)).clamp_min(1)).square().mean()
    torch.testing.assert_close(loss, expected)
    gradient = torch.autograd.grad(loss, logits)[0]
    assert torch.count_nonzero(gradient[1]) == 0
    order = torch.tensor([2,0,1])
    other = logits.detach()[order].clone().requires_grad_()
    torch.testing.assert_close(objective(other, eligible[order]), loss)
    permuted = torch.autograd.grad(objective(other, eligible[order]), other)[0]
    torch.testing.assert_close(permuted, gradient[order])
    empty = torch.zeros_like(eligible)
    zero = objective(logits, empty)
    assert zero == 0
    zero_gradient = torch.autograd.grad(zero, logits)[0]
    assert torch.isfinite(zero_gradient).all() and torch.count_nonzero(zero_gradient) == 0


def test_squared_penalty_preserves_group_multiplicity_and_separates_scales():
    base = torch.randn(2, 1, 4, dtype=torch.float64, requires_grad=True)
    losses = []
    gradients = []
    for group in (2, 5):
        z = base.expand(2, group, 4)
        mask = torch.ones_like(z, dtype=torch.bool)
        loss = objective(z, mask)
        losses.append(loss)
        gradients.append(torch.autograd.grad(loss, base)[0])
    torch.testing.assert_close(*losses)
    torch.testing.assert_close(*gradients)
    z1 = torch.tensor([.2,.7], dtype=torch.float64).logit()[:,None,None].expand(2,2,4).clone().requires_grad_()
    z2 = torch.tensor([.8,.4], dtype=torch.float64).logit()[:,None,None].expand(2,2,4).clone().requires_grad_()
    e1 = torch.ones_like(z1, dtype=torch.bool)
    e2 = torch.zeros_like(e1);e2[...,0] = True
    extra = ((z2, torch.zeros_like(e2), e2),)
    actual = objective(z1, e1, extra=extra)
    expected = .1 * torch.tensor([[.2,.7],[.8,.4]], dtype=z1.dtype).square().mean(1).sum()
    torch.testing.assert_close(actual, expected)
    gradients = torch.autograd.grad(actual, (z1, z2))
    assert torch.isfinite(gradients[0]).all() and torch.isfinite(gradients[1]).all()
    assert torch.count_nonzero(gradients[1][~e2]) == 0


def test_linear_penalty_retains_global_eligible_weighting():
    z = torch.tensor([.1,.9], dtype=torch.float64).logit()[:,None,None].expand(2,2,3).clone().requires_grad_()
    e = torch.ones_like(z, dtype=torch.bool);e[0] = False;e[0,0,0] = True
    torch.testing.assert_close(objective(z,e,power=1), .1*(z.sigmoid()*e).sum()/e.sum())


def test_window_squared_penalty_matches_weighted_microbatch_gradients():
    torch.manual_seed(65)
    features = torch.randn(5,2,4,3,dtype=torch.float64)
    eligibility = torch.rand(5,2,4) > .3
    eligibility[1] = False
    full = torch.randn(3,dtype=torch.float64,requires_grad=True)
    split = full.detach().clone().requires_grad_()
    loss = objective((features*full).sum(-1),eligibility)
    loss.backward()
    pieces = []
    for lo,hi in ((0,2),(2,4),(4,5)):
        part = objective((features[lo:hi]*split).sum(-1),eligibility[lo:hi]) * ((hi-lo)/5)
        part.backward()
        pieces.append(part.detach())
    torch.testing.assert_close(sum(pieces),loss,atol=1e-14,rtol=0)
    torch.testing.assert_close(split.grad,full.grad,atol=1e-14,rtol=0)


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
    # Heterogeneous windows distinguish mean-of-squares from square-of-mean.
    z = torch.stack((torch.linspace(-8, 8, 128, device='cuda'),
                     torch.full((128,), -4., device='cuda'))).unsqueeze(1).requires_grad_()
    a = torch.rand(2,5,128,device='cuda') < .5
    mask = torch.ones_like(a); mask[..., -1] = False
    costs = torch.rand(2,5,128,device='cuda')
    selected = costs[:,:1].clone().requires_grad_()
    try:
        # Default repeated-demand admission requires four requests.
        for _ in range(5):
            policies = [(z.expand_as(a), a, mask)]
            eager = m._result([],None,policies,byte_objective=(None,costs),byte_loss=selected.mean())
            with torch.autocast('cuda', dtype=torch.bfloat16):
                replay = graph(costs.new_empty(0),selected,costs,policies,False)
            torch.testing.assert_close(eager['loss'],replay['loss'])
            torch.testing.assert_close(torch.autograd.grad(eager['loss'],z)[0],torch.autograd.grad(replay['loss'],z)[0],atol=1e-6,rtol=1e-4)
        assert graph.hits >= 1
    finally: graph.clear()


def test_independent_scale_weights_gradients_and_empty_upper_windows():
    z0=torch.tensor([.1,.7],dtype=torch.float64).logit()[:,None,None].expand(2,3,4).clone().requires_grad_()
    z1=torch.tensor([.8,.3],dtype=torch.float64).logit()[:,None,None].expand(2,3,4).clone().requires_grad_()
    e0=torch.ones_like(z0,dtype=torch.bool)
    e1=torch.zeros_like(e0);e1[0,:,0]=True
    extra=((z1,torch.zeros_like(e1),e1),)
    actual=objective(z0,e0,extra=extra,levels=(.2,.7))
    expected=.2*z0.sigmoid().mean((-2,-1)).square().mean()+.7*torch.stack((z1[0,:,0].sigmoid().mean().square(),z1[1].sum()*0)).mean()
    torch.testing.assert_close(actual,expected)
    got=torch.autograd.grad(actual,(z0,z1),retain_graph=True)
    ref=torch.autograd.grad(expected,(z0,z1))
    for a,b in zip(got,ref):torch.testing.assert_close(a,b)
    assert torch.count_nonzero(got[1][1])==0
    # Changing the other scale's lambda does not dilute this scale's gradient.
    changed=objective(z0,e0,extra=extra,levels=(.2,0.))
    torch.testing.assert_close(torch.autograd.grad(changed,z0)[0],got[0])
