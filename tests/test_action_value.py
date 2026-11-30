"""Independent return references and fast-backend checks for value regression."""
import copy
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from model.attention_hierarchy import AttentionHierarchy
from model.routed import action_value_loss


def reference_loss(costs, utility, actions, gamma, kind="mse", delta=1., eligible=None):
    terms = []
    for b in range(costs.size(0)):
        for t in range(costs.size(2) - 1):
            groups = [[], []]
            for g in range(costs.size(1)):
                if eligible is not None and not eligible[b, g, t]:
                    continue
                reward = -sum(gamma ** (s - t - 1) * costs[b, g, s].detach()
                              for s in range(t + 1, costs.size(2)))
                groups[int(actions[b, g, t])].append(reward)
            if all(groups):
                target = torch.stack(groups[1]).mean() - torch.stack(groups[0]).mean()
                terms.append(.5 * (utility[b, t] - target).square() if kind == "mse" else
                             F.huber_loss(utility[b, t], target, delta=delta))
    return torch.stack(terms).mean() if terms else utility.sum() * 0


@pytest.mark.parametrize("gamma", [0., .7, 1.])
@pytest.mark.parametrize("kind", ["mse", "huber"])
def test_masked_returns_and_gradients_match_literal_formula(gamma, kind):
    torch.manual_seed(51)
    costs = torch.rand(2, 5, 9).requires_grad_()
    utility = torch.randn(2, 9, requires_grad=True)
    actions = torch.rand(2, 5, 9) < .4
    actions[0, :, 2] = False  # No valid comparison at this position.
    eligible = torch.ones_like(actions)
    eligible[1, :, 3] = False
    loss = action_value_loss(costs, utility, actions, eligible, routing_decay=gamma,
                             loss_kind=kind, huber_delta=.3)
    expected = reference_loss(costs, utility, actions, gamma, kind, .3, eligible)
    torch.testing.assert_close(loss, expected)
    grad, = torch.autograd.grad(loss, utility, retain_graph=True)
    torch.testing.assert_close(grad, torch.autograd.grad(expected, utility)[0])
    assert not grad[:, -1].any() and grad[0, 2] == 0 and grad[1, 3] == 0
    loss.backward()
    assert costs.grad is None


def test_sign_multiplicity_no_length_normalization_and_equal_returns():
    # Three emits (including a duplicate), two skips; only action 0 differs.
    costs = torch.tensor([[[99., 1., 1.], [99., 1., 1.], [99., 3., 1.],
                           [99., 5., 1.], [99., 7., 1.]]])
    actions = torch.tensor([[[1, 0, 0], [1, 0, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0]]]).bool()
    utility = torch.zeros(1, 3, requires_grad=True)
    loss = action_value_loss(costs, utility, actions)
    loss.backward()
    # U = mean(6,8) - mean(2,2,4) = 13/3; positive target pushes u up.
    torch.testing.assert_close(utility.grad[0, 0], torch.tensor(-13 / 3))
    utility.grad = None
    negative = action_value_loss(-costs, utility, actions)
    negative.backward()
    assert utility.grad[0, 0] > 0
    utility = torch.ones(1, 3, requires_grad=True)
    equal = action_value_loss(costs[:, :1].expand_as(costs), utility, actions)
    equal.backward()
    # Equal rewards with DIFFERENT actions train utility toward zero, not skip.
    assert equal == .5 and utility.grad[0, 0] == 1


@pytest.mark.parametrize("length,group", [(7, 5), (1, 5), (7, 1)])
def test_no_comparisons_connected_zero(length, group):
    utility = torch.randn(2, length, requires_grad=True)
    costs = torch.rand(2, group, length, requires_grad=True)
    loss = action_value_loss(costs, utility, torch.ones_like(costs, dtype=torch.bool))
    loss.backward()
    assert loss == 0 and torch.equal(utility.grad, torch.zeros_like(utility))
    assert costs.grad is None


def test_configuration_and_initial_probability():
    from experiments.experiment import models
    config = SimpleNamespace(layers_per_scale=[[2], [1, 1]], width=8, head_dim=4,
                             lambda_byte=1., lambda_route=.7, rl_objective="action-value",
                             policy_temperature=2.5, init_emit_prob=.2)
    instances = models(config, torch.device('cpu'))
    assert not instances['2'].gates  # Baselines still have only the byte objective.
    model = instances['1-1']
    assert model.lambda_route == .7 and model.count_advantage_scale == 0
    assert not model.count_standardized_advantage
    utility = model.gates[0](torch.randn(2, 3, 8))
    torch.testing.assert_close(model.policy_probability(utility), torch.full_like(utility, .2))
    assert AttentionHierarchy((1, 1), dim=8).count_standardized_advantage
    for invalid in [dict(policy_temperature=0), dict(policy_temperature=float('nan')),
                    dict(value_loss='invalid'), dict(value_huber_delta=0),
                    dict(lambda_emit=.1), dict(lambda_count_advantage=.01),
                    dict(token_count_penalty=True), dict(count_standardized_advantage=True),
                    dict(count_modulated_advantage=True)]:
        with pytest.raises(ValueError):
            AttentionHierarchy((1, 1), dim=8, rl_objective='action-value', **invalid)
    from model.multiscale_attention import MultiscaleAttentionHierarchy
    with pytest.raises(ValueError, match='middle states'):
        MultiscaleAttentionHierarchy((1, 1, 1), rl_objective='action-value')


def test_eager_sampling_and_reported_probability_use_utility_temperature():
    model = AttentionHierarchy((1, 1), dim=8, rl_objective='action-value', policy_temperature=3.)
    available = torch.ones(2, 5, 11, dtype=torch.bool)
    utility = torch.linspace(-4, 4, 22).reshape(2, 1, 11).requires_grad_()
    endpoints = torch.arange(11).expand_as(available)
    for threshold in [None, .7]:
        torch.manual_seed(85)
        p = (utility.detach().expand_as(available) / 3.).sigmoid()
        expected = torch.rand_like(p) < p if threshold is None else p >= threshold
        torch.manual_seed(85)
        policy, *_ = model._emit_intervals(0, None, None, available, endpoints, available,
                                          threshold=threshold, pool=False, precomputed_logits=utility)
        assert torch.equal(policy[1], expected)
        result = model._result([], None, [policy], byte_objective=(None, torch.zeros_like(p)))
        torch.testing.assert_close(result['probabilities'][0], p)
        torch.testing.assert_close(policy[0], utility.expand_as(available))


def test_value_gradient_reaches_fine_encoder_but_not_reward_predictor():
    torch.manual_seed(91)
    model = AttentionHierarchy((1, 1), dim=8, rl_objective='action-value', lambda_byte=0.)
    torch.nn.init.normal_(model.gates[0][-1].weight, std=.1)
    tokens = torch.randint(256, (2, 7))
    fine = model.embedding(tokens)
    utility = model.gates[0](fine).squeeze(-1)[:, None].expand(2, 5, 7)
    # A differentiable reward source must not receive regression gradients.
    costs = model.readout(fine).square().mean(-1)[:, None].expand_as(utility)
    masks = torch.zeros_like(utility, dtype=torch.bool)
    masks[:, 0] = True
    result = model._result([], None, [(utility, masks, torch.ones_like(masks))],
                           byte_objective=(None, costs), byte_loss=costs.new_zeros(()))
    result['loss'].backward()
    assert model.embedding.weight.grad.norm() > 0
    assert model.gates[0][-1].weight.grad.norm() > 0
    assert model.readout.weight.grad is None


@pytest.mark.compile
@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA fast backend')
def test_value_fast_dedup_replay_gradients_and_adamw():
    from experiments.backbone_graph import AttentionBackboneGraphs
    torch.manual_seed(823)
    reference = AttentionHierarchy((1, 1), dim=32, heads=1, post_depth=1,
        rl_objective='action-value', policy_temperature=2., routing_decay=.7).cuda()
    torch.nn.init.normal_(reference.gates[0][-1].weight, std=.05)
    optimized = copy.deepcopy(reference)
    optimized.single_route_ntp = optimized.deduplicate_routes = optimized.optimize_routes = True
    for model in [reference, optimized]:
        model.compile_byte_objective()
    graphs = AttentionBackboneGraphs(optimized, 2, reward_replay=True, selected_replay=True,
                                    coarse_bucket_size=128, reward_cache=2)
    opts = [torch.optim.AdamW(m.parameters(), lr=.001) for m in [reference, optimized]]
    tokens = torch.randint(256, (2, 128), device='cuda')
    unique = torch.rand(2, 5, 128, device='cuda') < .3
    partial = unique[:, [0, 0, 1, 1, 2]]
    same = unique[:, :1].expand_as(unique)
    measurements = []
    try:
        for masks in [partial] * 3 + [same] * 3 + [unique]:
            # Isolate each update from accumulated BF16 drift.
            optimized.load_state_dict(reference.state_dict())
            opts[1].load_state_dict(copy.deepcopy(opts[0].state_dict()))
            values = []
            for model, opt, backend in zip([reference, optimized], opts, [None, graphs]):
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    result = model(tokens, 5, actions=(masks,), stage_backbone=backend)
                    loss = (result['byte_costs'][:, 0].mean() + result['route_loss']
                            if backend is None else result['loss'])
                loss.backward()
                values.append(result)
            for key in ['byte_costs', 'route_loss', 'probabilities']:
                a, b = values[0][key], values[1][key]
                torch.testing.assert_close(a, b, atol=.003, rtol=.02)
            ga, gb = [], []
            for (name, a), b in zip(reference.named_parameters(), optimized.parameters()):
                assert (a.grad is None) == (b.grad is None), name
                if a.grad is not None:
                    torch.testing.assert_close(a.grad, b.grad, atol=3e-4, rtol=.025, msg=name)
                    ga.append(a.grad.flatten()); gb.append(b.grad.flatten())
            a, b = torch.cat(ga), torch.cat(gb)
            gradient_error = float((a-b).norm() / a.norm())
            assert gradient_error < .02
            if masks is partial:
                assert reference.gates[0][-1].weight.grad.norm() > 0
                assert reference.embedding.weight.grad.norm() > 0
            for opt in opts:
                opt.step()
            parameter_error = max(float((a.detach()-b.detach()).abs().max())
                                  for a, b in zip(reference.parameters(), optimized.parameters()))
            measurements.append((gradient_error, parameter_error))
            # Full-group vs packed BF16 can flip near-zero gradients; AdamW's
            # first update may then differ by nearly 2*lr, as in REINFORCE tests.
            assert parameter_error < .0021
            for a, b in zip(reference.parameters(), optimized.parameters()):
                if a in opts[0].state:
                    for key in ['exp_avg', 'exp_avg_sq']:
                        torch.testing.assert_close(opts[0].state[a][key], opts[1].state[b][key],
                                                   atol=4e-5, rtol=.03)
        print('value full-group vs fast (gradient relative L2, parameter max abs):', measurements)
        assert graphs.upstream.graphs and graphs.selected.graphs and graphs.reward.graphs
        assert len(graphs.result.graphs) == 2 and graphs.result.hits > 0
        assert graphs.layout.hits > 0
    finally:
        graphs.clear()


@pytest.mark.compile
@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA result replay')
@pytest.mark.parametrize('kind', ['mse', 'huber'])
def test_identical_cost_regression_replay_gradients_and_adamw(kind):
    from experiments.region_graph import ResultGraphs
    model = AttentionHierarchy((1, 1), dim=8, rl_objective='action-value',
                               policy_temperature=2.5, value_loss=kind, routing_decay=.7).cuda()
    graphs = ResultGraphs(model)
    torch.manual_seed(71)
    initial = torch.randn(2, 1, 17, device='cuda')
    parameters = [torch.nn.Parameter(initial.clone()), torch.nn.Parameter(initial.clone())]
    opts = [torch.optim.AdamW([p], lr=.001) for p in parameters]
    costs = torch.rand(2, 5, 17, device='cuda', requires_grad=True)
    masks = torch.rand(2, 5, 17, device='cuda') < .4
    valid = torch.ones(2, 1, 17, dtype=torch.bool, device='cuda').expand_as(masks)
    selected = costs[:, :1].detach().clone().requires_grad_()
    scores = costs.new_empty(0)
    try:
        for shortcut in [False] * 3 + [True] * 3:
            actions = masks[:, :1].expand_as(masks) if shortcut else masks
            rewards = costs[:, :1].expand_as(costs) if shortcut else costs
            for index, (utility, opt) in enumerate(zip(parameters, opts)):
                opt.zero_grad(set_to_none=True)
                policies = [(utility.expand_as(actions), actions, valid)]
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    if index == 0:
                        result = model._result([], None, policies, byte_objective=(scores, rewards.detach()),
                                               byte_loss=selected.mean(), skip_routing=shortcut)
                    else:
                        result = graphs(scores, selected, rewards, policies, shortcut)
                result['loss'].backward()
            assert costs.grad is None
            torch.testing.assert_close(parameters[0].grad, parameters[1].grad, atol=1e-7, rtol=1e-6)
            for opt in opts:
                opt.step()
            torch.testing.assert_close(*parameters, atol=1e-7, rtol=1e-6)
            for key in ['step', 'exp_avg', 'exp_avg_sq']:
                torch.testing.assert_close(opts[0].state[parameters[0]][key], opts[1].state[parameters[1]][key],
                                           atol=1e-7, rtol=1e-6)
        assert len(graphs.graphs) == 2 and graphs.hits >= 4
    finally:
        graphs.clear()
