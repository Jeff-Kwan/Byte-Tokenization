import pytest
import torch
from model.architecture.attention_hierarchy import AttentionHierarchy
from model.objective.routed import RoutedByteModel


def objective(logits, eligible):
    model = RoutedByteModel()
    model.lambda_byte = 1.
    model.lambda_route = 0.
    model.lambda_emit = .1
    model.lambda_gate_softplus = 0.
    actions = torch.zeros_like(eligible)
    costs = torch.zeros_like(eligible, dtype=logits.dtype)
    return model._result(None, None, [(logits, actions, eligible)],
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


def test_confidence_penalty_and_gradient():
    m = AttentionHierarchy((1, 1), dim=8, lambda_emit=.1,
                           lambda_gate_confidence=1., gate_confidence_bound=4.,
                           lambda_route=0)
    z = torch.tensor([[[-6., -4., 0., 4., 7., 20.]]], requires_grad=True)
    a = torch.zeros(1, 3, 6, dtype=torch.bool)
    mask = torch.ones_like(a); mask[..., -1] = False
    costs = torch.zeros_like(a, dtype=torch.float)
    result = m._result(None, None, [(z.expand_as(a), a, mask)], byte_objective=(None, costs))
    expected = .1 * z[..., :5].sigmoid().mean().square() + (z[..., :5].abs()-4).relu().square().mean()
    torch.testing.assert_close(result['loss'], expected)
    torch.testing.assert_close(torch.autograd.grad(result['loss'], z)[0], torch.autograd.grad(expected, z)[0])


@pytest.mark.parametrize('power', [1., 2., 3.])
def test_softplus_penalty_values_gradients_masking_and_replay_region(power):
    from model.runtime.fixed_regions import ResultRegion
    m = AttentionHierarchy((1, 1), dim=8, lambda_route=0., lambda_emit=.2,
        lambda_gate_softplus=.3, gate_softplus_power=power,
        lambda_gate_confidence=.1, gate_confidence_bound=4.)
    z = torch.tensor([[[-1000., -2., 1., 8.]], [[-6., 0., 4., 1000.]],
                      [[0., 1., 2., 3.]]], dtype=torch.float64, requires_grad=True)
    eligible = torch.ones(3, 2, 4, dtype=torch.bool)
    eligible[0, :, -1] = False
    eligible[1, :, 1:] = False
    eligible[2] = False
    active = torch.tensor([False, True, True])
    actions = torch.zeros_like(eligible)
    costs = torch.zeros_like(actions, dtype=z.dtype)
    selected = costs[:, :1].clone().requires_grad_()
    # Independent window oracle: groups share the same gate predictions. The
    # rejected first window still receives both emission-suppression penalties.
    means = torch.stack((torch.nn.functional.softplus(z[0,0,:3]).mean(),
                         torch.nn.functional.softplus(z[1,0,:1]).mean(), z[2].sum()*0))
    rates = torch.stack((z[0,0,:3].sigmoid().mean(), z[1,0,:1].sigmoid().mean(), z[2].sum()*0))
    expected = (.3*means.pow(power).mean() + .2*rates.square().mean()
                + .1*(z[1,0,0].abs()-4).relu().square()*2/eligible.sum())
    region = ResultRegion(m, ((True,False),), True)
    actual = region(selected, costs, active, z, actions, eligible)
    torch.testing.assert_close(actual, expected)
    gradient = torch.autograd.grad(actual, z, retain_graph=True)[0]
    torch.testing.assert_close(gradient, torch.autograd.grad(expected, z)[0])
    assert torch.isfinite(gradient).all()
    assert torch.count_nonzero(gradient[2]) == 0
    assert gradient[0,0,-1] == 0
    # Stable softplus on extreme logits; G does not change window weighting.
    m.lambda_emit = m.lambda_gate_confidence = 0.
    all_eligible = torch.ones_like(z, dtype=torch.bool)
    only = m._emission_penalty([(z, None, all_eligible)])
    repeated = m._emission_penalty([(z.expand(-1,5,-1), None, all_eligible.expand(-1,5,-1))])
    torch.testing.assert_close(only, repeated)
    assert torch.isfinite(only)


def test_softplus_config_defaults_selection_and_validation():
    from experiments.tools.config import normalize_config
    from experiments.tools.model_factory import models
    base = dict(output='unused', layers_per_scale=[[1,1]], width=8, head_dim=4)
    old = normalize_config(base)
    assert old.lambda_gate_softplus == 0. and old.gate_softplus_power == 1.
    configured = normalize_config(dict(base,lambda_emit=0.,lambda_gate_softplus=.1,gate_softplus_power=2.))
    model = next(iter(models(configured, 'cpu').values()))
    assert model.lambda_emit == 0. and model.lambda_gate_softplus == .1 and model.gate_softplus_power == 2.
    assert model.state_dict().keys() == next(iter(models(old,'cpu').values())).state_dict().keys()
    for key,value in [('lambda_gate_softplus',-1.),('lambda_gate_softplus',float('nan')),
                      ('gate_softplus_power',0.),('gate_softplus_power',float('inf'))]:
        with pytest.raises(ValueError,match='softplus'):
            normalize_config(dict(base,**{key:value}))
