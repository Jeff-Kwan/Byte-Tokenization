import pytest
import torch

from model.hierarchy import HierarchicalModel, routing_loss


def test_only_later_byte_costs_credit_each_action():
    # One sequence, three tokenizations. Large unequal first-byte errors must
    # have no effect on any action, and the final action has no future cost.
    costs = torch.tensor([[[99., 3., 2.], [71., 1., 2.], [57., 2., 5.]]],
                         requires_grad=True)
    logits = torch.zeros_like(costs, requires_grad=True)
    actions = torch.tensor([[[True, False, True], [False, True, False], [True, True, False]]])
    routing_loss(costs, logits, actions).backward()

    # Raw suffix sums are [5, 3, 7] and [2, 2, 5]. Subtract each row's
    # peer mean, divide by T, then average the policy gradients across G.
    centered = torch.tensor([[[0., -1.5, 0.], [-3., -1.5, 0.], [3., 3., 0.]]])
    expected = centered * (actions.float() - 0.5) / 9
    torch.testing.assert_close(logits.grad, expected)
    assert costs.grad is None


@pytest.mark.parametrize("decay", [0.0, 0.7, 1.0])
def test_routing_decay_matches_explicit_future_costs(decay):
    costs = torch.arange(14.).square().reshape(1, 2, 7)
    logits = torch.zeros_like(costs, requires_grad=True)
    actions = torch.ones_like(costs, dtype=torch.bool)
    routing_loss(costs, logits, actions, routing_decay=decay).backward()
    expected = torch.zeros_like(costs)
    for t in range(7):
        for u in range(t + 1, 7):
            expected[..., t] += decay**(u-t-1) * (costs[..., u] - costs.flip((1,))[..., u])
    torch.testing.assert_close(logits.grad, expected * 0.5 / (2 * 7))


@pytest.mark.parametrize("objective", ["l1", "cosine"])
def test_interval_mean_forecasts_start_at_the_next_byte(objective):
    torch.manual_seed(13)
    model = HierarchicalModel([1, 2], dim=4, head_dim=2,
                              coarse_objective=objective, lambda_byte=0.25, lambda_coarse=0.5, lambda_route=2.)
    model.forecasts[0] = torch.nn.Identity()
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6]])
    routes = torch.tensor([[[False, True, False, False, True, False], [False] * 6]])
    embedding = model.scales[0].embeddings
    # Isolate interval pooling and forecast alignment from sequence mixing.
    for scale in model.scales:
        scale.layers = torch.nn.ModuleList()
        scale.norm = torch.nn.Identity()
    with torch.no_grad():
        # Make epsilon significant so RMSNorm(sum) and RMSNorm(mean) differ.
        embedding.weight.mul_(1e-3)
        hidden = embedding(tokens)[0]
        first = model.pool_norms[0](hidden[:2].mean(0))
        second = model.pool_norms[0](hidden[2:5].mean(0))
        zero = torch.zeros_like(first)
        emitted = torch.stack((zero, first, first, first, second, second))
        context = model.forecast_norms[0](torch.stack((emitted, zero.expand_as(emitted))))
        expected = model.readout(torch.cat((hidden.expand_as(context), context), -1))
        result = model(tokens, group_size=2, actions=(routes,))
        routes[..., 4] = False
        assert model(tokens, group_size=2, actions=(routes,))["coarse_loss"].item() == 0
        assert model(tokens, group_size=2, actions=(torch.zeros_like(routes),))["coarse_loss"].item() == 0
    torch.testing.assert_close(result["logits"][0], expected)
    torch.testing.assert_close(result["loss"], 0.25 * result["byte_loss"]
                               + 0.5 * result["coarse_loss"] + 2 * result["route_loss"])
    distance = ((first - second).abs().mean() if objective == "l1" else
                1 - first.dot(second) / (first.norm() * second.norm()))
    torch.testing.assert_close(result["coarse_loss"], distance / 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="upstream kernels require an accelerator")
def test_four_scales_align_nested_emissions_to_future_bytes():
    torch.manual_seed(17)
    depths = [2, 1, 1, 1]
    class SumPool(torch.nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.dim = dim

        def forward(self, hidden, ends):
            self.ends = ends
            positions = torch.arange(hidden.size(2), device=hidden.device)
            member = (ends[..., :-1, None] <= positions) & (positions < ends[..., 1:, None])
            return member.to(hidden.dtype) @ hidden

    model = HierarchicalModel(depths, dim=64, head_dim=32, pooling_factory=SumPool).cuda().eval()
    pools = [module for module in model.modules() if isinstance(module, SumPool)]
    assert [pool.dim for pool in pools] == [64] * 3
    assert [len(scale.layers) for scale in model.scales] == depths
    x = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], device="cuda")
    lower = torch.zeros((1, 2, 8), device="cuda", dtype=torch.bool)
    lower[..., 1::2] = True
    middle = torch.zeros_like(lower)
    middle[..., [3, 7]] = True
    upper = torch.zeros_like(lower)
    upper[0, 0, 3] = True
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(x, 2, actions=(lower, middle, upper))
    assert [pool.ends[0, 0].tolist() for pool in pools] == [[0, 2, 4, 6, 8], [0, 2, 4], [0, 1]]
    assert pools[-1].ends[0, 1].tolist() == [0, 0]  # padded route with no emission
    for actual, replay in zip(out["actions"], (lower, middle, upper), strict=True):
        assert torch.equal(actual, replay)
    costs = out["byte_costs"][0]
    torch.testing.assert_close(costs[0, :4], costs[1, :4])
    assert not torch.equal(costs[0, 4:], costs[1, 4:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="upstream kernels require an accelerator")
def test_single_scale_matches_upstream_next_byte_logits():
    from fla.models.gated_deltanet import GatedDeltaNetForCausalLM
    from model.gdn import byte_config

    torch.manual_seed(23)
    upstream = GatedDeltaNetForCausalLM(byte_config(64, 32, 2)).cuda().eval()
    model = HierarchicalModel([2], dim=64, head_dim=32).cuda().eval()
    x = torch.randint(0, 256, (2, 16), device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        # Nonuniform gains expose an extra application of the final RMSNorm.
        upstream.model.norm.weight.copy_(torch.linspace(0.25, 2, 64, device="cuda"))
        model.scales[0].load_state_dict(upstream.model.state_dict())
        model.readout.load_state_dict(upstream.lm_head.state_dict())
        result = model(x)
        expected = upstream(input_ids=x).logits
    assert len(model.gates) == 0
    assert result["actions"] == ()
    torch.testing.assert_close(result["loss"], result["byte_loss"])
    torch.testing.assert_close(result["logits"].float(), expected[:, None].float(), rtol=0, atol=0)


def test_token_count_cost_is_centered_per_window_before_discounting():
    costs = torch.zeros(2, 2, 4)
    actions = torch.tensor([[[1, 1, 1, 1], [0, 1, 0, 1]],
                            [[1, 0, 0, 0], [0, 0, 0, 1]]], dtype=torch.bool)
    logits = torch.zeros_like(costs, requires_grad=True)
    loss = routing_loss(costs, logits, actions, routing_decay=0.5, token_count_normalizer=0.5)
    grad, = torch.autograd.grad(loss, logits)
    # Counts on window 0 yield costs 2 and 1; window 1 has equal counts.
    suffix = torch.tensor([1.75, 1.5, 1., 0.]) / 4
    expected = torch.zeros_like(costs)
    expected[0] = torch.tensor([[1.], [-1.]]) * suffix * (actions[0].float() - .5) / 4
    torch.testing.assert_close(grad, expected)


def test_separate_count_advantage_credits_final_decision():
    costs = torch.zeros(1, 2, 4)
    actions = torch.tensor([[[1, 1, 0, 1], [1, 0, 0, 0]]], dtype=torch.bool)
    logits = torch.zeros_like(costs, requires_grad=True)
    loss = routing_loss(costs, logits, actions, routing_decay=.95, count_advantage_scale=.01 / .5)
    grad, = torch.autograd.grad(loss, logits)
    relative_cost = torch.tensor([[[1.], [-1.]]])
    torch.testing.assert_close(grad, .01 * relative_cost * (actions.float() - .5) / 2)


@pytest.mark.parametrize("normalizer", [None, 0.5])
def test_shared_prediction_advantage_matches_independent_gate_gradients(normalizer):
    from unittest.mock import patch
    from model import routed

    torch.manual_seed(41)
    costs = torch.randn(2, 3, 7, requires_grad=True)
    logits = [torch.randn_like(costs, requires_grad=True) for _ in range(2)]
    first = torch.rand_like(costs) < .5
    second = (torch.rand_like(costs) < .5) & first
    policies = [(logits[0], first, torch.ones_like(first)), (logits[1], second, first)]
    expected = sum(routing_loss(costs, *policy, routing_decay=.999,
                                token_count_normalizer=normalizer, count_advantage_scale=.04)
                   for policy in policies)
    expected_grads = torch.autograd.grad(expected, (costs, *logits), allow_unused=True)

    model = routed.RoutedByteModel()
    model.lambda_byte = model.lambda_route = 1.
    model.lambda_emit = 0.
    model.routing_decay = .999
    model.token_count_normalizer = normalizer
    model.count_advantage_scale = .04
    with patch.object(model, "_byte_objective", return_value=(None, costs)), \
            patch.object(routed, "_prediction_advantage", wraps=routed._prediction_advantage) as compute:
        actual = model._result([], torch.zeros(2, 7, dtype=torch.long), policies)["route_loss"]
        assert compute.call_count == (1 if normalizer is None else 2)
    actual_grads = torch.autograd.grad(actual, (costs, *logits), allow_unused=True)
    torch.testing.assert_close(actual, expected)
    assert actual_grads[0] is expected_grads[0] is None
    for actual_grad, expected_grad in zip(actual_grads[1:], expected_grads[1:]):
        torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.parametrize("decay", [0., .95, 1.])
@pytest.mark.parametrize("prior_probability", [0., .5])
def test_count_modulation_matches_reward_recurrence_and_gradients(decay, prior_probability):
    torch.manual_seed(8)
    costs = torch.randn(2, 3, 6, requires_grad=True)
    # Equal rewards must give zero signal even when emission counts differ.
    with torch.no_grad():
        costs[1].fill_(2.)
    actions = torch.rand(2, 3, 6) < .5
    eligible = torch.ones_like(actions)
    eligible[0, 1, 2] = False
    logits = torch.randn_like(costs, requires_grad=True)
    actual = routing_loss(costs, logits, actions, eligible, routing_decay=decay,
                          count_modulated_advantage=True, count_prior_probability=prior_probability)
    reward = torch.zeros(2, 3)
    count = torch.zeros(2, 3)
    shaped = torch.zeros_like(costs)
    horizon = 0.
    for t in reversed(range(6)):
        horizon = 1 + decay * horizon
        count = (actions[..., t] & eligible[..., t]).float() + decay * count
        if t < 5:
            reward = -costs.detach()[..., t + 1] + decay * reward
        for i in range(3):
            peers = [j for j in range(3) if j != i]
            advantage = reward[:, i] - reward[:, peers].mean(1)
            prior = 1 + prior_probability * horizon
            ratio = (count[:, peers].mean(1) + prior) / (count[:, i] + prior)
            shaped[:, i, t] = advantage.clamp_min(0) * ratio + advantage.clamp_max(0)
    log_pi = torch.nn.functional.logsigmoid(torch.where(actions, logits, -logits))
    expected = -(shaped * log_pi * eligible).sum(-1).mean() / 6
    torch.testing.assert_close(actual, expected)
    grad, cost_grad = torch.autograd.grad(actual, (logits, costs), allow_unused=True)
    expected_grad, = torch.autograd.grad(expected, logits)
    torch.testing.assert_close(grad, expected_grad)
    assert cost_grad is None
    assert torch.count_nonzero(grad[1]) == 0
    assert torch.count_nonzero(grad[..., -1]) == 0


def test_conv_count_modulation_replaces_penalties():
    from model.conv_unet import ConvUNet

    model = ConvUNet([1, 1, 1], dim=4, count_modulated_advantage=True)
    assert model.count_advantage_scale == model.lambda_emit == 0
    assert model.token_count_normalizer is None
    for penalty in ({"lambda_emit": .02}, {"token_count_penalty": True}, {"lambda_count_advantage": .01}):
        with pytest.raises(ValueError, match="replaces additive"):
            ConvUNet([1, 1, 1], dim=4, count_modulated_advantage=True, **penalty)


@pytest.mark.parametrize("decay", [0., .95, 1.])
def test_standardized_efficiency_matches_explicit_rewards_variance_and_gradient(decay):
    from model.routed import standardized_efficiency_weights, _prediction_advantage

    torch.manual_seed(31)
    costs = torch.randn(2, 4, 7, requires_grad=True)
    logits = torch.randn_like(costs, requires_grad=True)
    actions = torch.rand_like(costs) < logits.detach().sigmoid()
    eligible = torch.ones_like(actions)
    eligible[0, 2, 1::2] = False
    probability = logits.detach().sigmoid()
    shaped = torch.zeros_like(costs)
    for t in range(6):
        reward, counts, variances = (torch.zeros(2, 4) for _ in range(3))
        for s in range(t, 7):
            counts += decay**(s-t) * (actions[..., s] & eligible[..., s])
            variances += decay**(2*(s-t)) * probability[..., s] * (1-probability[..., s]) * eligible[..., s]
            if s > t:
                reward -= decay**(s-t-1) * costs.detach()[..., s]
        for b in range(2):
            advantage, z = torch.zeros(4), torch.zeros(4)
            for i in range(4):
                peers = [j for j in range(4) if j != i]
                advantage[i] = reward[b, i] - reward[b, peers].mean()
                v = variances[b, i] + variances[b, peers].sum()/9
                z[i] = (counts[b, peers].mean()-counts[b, i])/v.sqrt() if v > 0 else 0.
            positive = (advantage > 0) & eligible[b, :, t]
            weights = torch.ones(4)
            if positive.any():
                weights[positive] = (z[positive]/8).softmax(0) * positive.sum()
            shaped[b, :, t] = advantage * weights
    log_pi = torch.nn.functional.logsigmoid(torch.where(actions, logits, -logits))
    expected = -(shaped * log_pi * eligible).sum(-1).mean() / 7
    actual = routing_loss(costs, logits, actions, eligible, routing_decay=decay,
                          count_standardized_advantage=True, efficiency_temperature=8.)
    torch.testing.assert_close(actual, expected)
    grad, cost_grad = torch.autograd.grad(actual, (logits, costs), allow_unused=True)
    expected_grad, = torch.autograd.grad(expected, logits)
    torch.testing.assert_close(grad, expected_grad)
    assert cost_grad is None
    assert not grad[..., -1].any()
    advantage = _prediction_advantage(costs, decay)
    weights = standardized_efficiency_weights(advantage, logits, actions, eligible,
                                             routing_decay=decay)
    positive = (advantage < 0) & eligible[..., :-1]
    torch.testing.assert_close((weights * positive).sum(1), positive.sum(1).float())
    assert not weights.requires_grad


def test_standardized_efficiency_neutral_subsets_and_zero_variance():
    from model.routed import standardized_efficiency_weights

    logits = torch.tensor([[[1000., -1000., 1000.]]]).expand(1, 4, 3)
    actions = logits > 0
    for advantage in (torch.ones(1, 4, 2), -torch.ones(1, 4, 2),
                      torch.tensor([[[-2., 0.], [1., 0.], [1., 0.], [1., 0.]]])):
        weights = standardized_efficiency_weights(advantage, logits, actions)
        torch.testing.assert_close(weights, torch.ones_like(weights))
    # A single positive remains neutral even with unequal sampled counts.
    actions = torch.tensor([[[1, 0, 1], [0, 1, 0], [1, 1, 1], [0, 0, 0]]], dtype=torch.bool)
    weights = standardized_efficiency_weights(advantage, torch.zeros_like(logits), actions)
    torch.testing.assert_close(weights, torch.ones_like(weights))


def test_standardized_efficiency_configuration():
    from model.conv_unet import ConvUNet

    model = ConvUNet([1, 1, 1], dim=4, count_standardized_advantage=True, efficiency_temperature=6.)
    assert model.efficiency_temperature == 6.
    assert model.count_advantage_scale == model.lambda_emit == 0
    for extra in ({"lambda_emit": .01}, {"lambda_count_advantage": .01},
                  {"token_count_penalty": True}, {"count_modulated_advantage": True},
                  {"efficiency_temperature": 0}, {"efficiency_temperature": float("nan")}):
        with pytest.raises(ValueError):
            ConvUNet([1, 1, 1], dim=4, count_standardized_advantage=True, **extra)


@pytest.mark.parametrize("scale", [1., 1e-20])
def test_efficiency_mass_preserves_positive_sum_and_policy_gradient(scale):
    from model.routed import standardized_efficiency_weights

    torch.manual_seed(92)
    logits = torch.randn(1, 4, 5, requires_grad=True)
    actions = torch.rand_like(logits) < .5
    advantage = torch.tensor([[[-1., -3., 0., 1.], [-3., 1., 0., 1.],
                               [2., 1., 0., 1.], [2., 1., 0., 1.]]]) * scale
    mean = standardized_efficiency_weights(advantage, logits, actions, normalization="mean")
    mass = standardized_efficiency_weights(advantage, logits, actions, normalization="mass")
    positive = (-advantage).clamp_min(0)
    actual = positive * mass
    total = positive.sum(1, keepdim=True)
    expected = positive * mean
    expected = expected * total / expected.sum(1, keepdim=True).clamp_min(1e-38)
    torch.testing.assert_close(actual / scale, expected / scale)
    torch.testing.assert_close(actual.sum(1) / scale, total.squeeze(1) / scale)
    torch.testing.assert_close(mass[advantage >= 0], torch.ones_like(mass[advantage >= 0]))
    assert not mass.requires_grad
    loss = routing_loss(torch.zeros_like(logits), logits, actions,
                        prediction_advantage=advantage, count_standardized_advantage=True,
                        efficiency_normalization="mass")
    grad, = torch.autograd.grad(loss, logits)
    expected_grad = torch.nn.functional.pad(advantage * mass, (0, 1)) * (actions.float()-logits.detach().sigmoid()) / 4
    torch.testing.assert_close(grad / scale, expected_grad / scale)


@pytest.mark.parametrize("decay", [0., .95, 1.])
def test_sign_mass_formula_conservation_and_policy_gradient(decay):
    from model.routed import standardized_efficiency_weights
    # Shared p across trajectories, exactly matching the proposed variance.
    logits = torch.zeros(1, 4, 5, requires_grad=True)
    actions = torch.tensor([[[0,0,0,0,0], [1,1,1,1,1],
                              [0,0,0,0,0], [1,1,1,1,1]]], dtype=torch.bool)
    reward = torch.tensor([[[1.,0.,2.,0.], [3.,1.,0.,0.],
                            [-1.,-1.,-1.,0.], [-3.,0.,-1.,0.]]], requires_grad=True)
    weights = standardized_efficiency_weights(-reward, logits, actions,
                                              routing_decay=decay, temperature=4.,
                                              normalization="sign-mass")
    shaped = reward.detach() * weights
    expected = torch.zeros_like(shaped)
    for t in range(4):
        discounts = decay ** torch.arange(5-t, dtype=torch.float)
        counts = (actions[0,:,t:] * discounts).sum(-1)
        variance = .25 * discounts.square().sum()
        z = ((counts.sum()-counts)/3-counts) / ((4/3)*variance).sqrt()
        for sign in (1., -1.):
            subset = reward.detach()[0,:,t] * sign > 0
            mass = reward.detach()[0,subset,t].abs()
            tilted = mass * (sign*z[subset]/4).exp()
            if mass.numel():
                expected[0,subset,t] = sign * mass.sum() * tilted/tilted.sum()
    torch.testing.assert_close(shaped, expected)
    for sign in (1., -1.):
        mask = reward.detach() * sign > 0
        torch.testing.assert_close((shaped*mask).sum(1), (reward.detach()*mask).sum(1))
    torch.testing.assert_close(shaped.sum(1), torch.zeros_like(shaped.sum(1)), atol=1e-6, rtol=0)
    assert weights[0,0,0] > weights[0,1,0]  # efficient success
    assert weights[0,2,0] < weights[0,3,0]  # efficient failure
    assert not weights.requires_grad
    loss = routing_loss(torch.zeros_like(logits), logits, actions,
                        prediction_advantage=-reward, routing_decay=decay,
                        count_standardized_advantage=True, efficiency_temperature=4.,
                        efficiency_normalization="sign-mass")
    grad, reward_grad = torch.autograd.grad(loss, (logits, reward), allow_unused=True)
    assert reward_grad is None
    expected_grad = torch.nn.functional.pad(-shaped, (0,1)) * (
        actions.float()-logits.detach().sigmoid())/4
    torch.testing.assert_close(grad, expected_grad)


def test_sign_mass_zero_variance_and_eligible_subsets():
    from model.routed import standardized_efficiency_weights
    advantage = torch.tensor([[[-1.,0.], [1.,0.], [-2.,0.], [2.,0.]]])
    logits = torch.full((1,4,3), float("inf"))
    actions = torch.ones_like(logits, dtype=torch.bool)
    weights = standardized_efficiency_weights(advantage, logits, actions, normalization="sign-mass")
    torch.testing.assert_close(weights, torch.ones_like(weights))
    eligible = torch.zeros_like(actions)
    eligible[:, :2] = True  # one eligible member of each sign: neutral
    weights = standardized_efficiency_weights(advantage, torch.zeros_like(logits), actions,
                                              eligible, normalization="sign-mass")
    torch.testing.assert_close(weights, torch.ones_like(weights))
