import itertools
import pytest
import torch

from model.objective.routed import routing_loss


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


def test_shared_prediction_advantage_matches_independent_gate_gradients():
    from unittest.mock import patch
    from model.objective import routed

    torch.manual_seed(41)
    costs = torch.randn(2, 3, 7, requires_grad=True)
    logits = [torch.randn_like(costs, requires_grad=True) for _ in range(2)]
    first = torch.rand_like(costs) < .5
    second = (torch.rand_like(costs) < .5) & first
    policies = [(logits[0], first, torch.ones_like(first)), (logits[1], second, first)]
    expected = sum(routing_loss(costs, *policy, routing_decay=.999)
                   for policy in policies)
    expected_grads = torch.autograd.grad(expected, (costs, *logits), allow_unused=True)

    model = routed.RoutedByteModel()
    model.lambda_byte = model.lambda_route = 1.
    model.lambda_emit = 0.
    model.routing_decay = .999
    with patch.object(model, "_byte_objective", return_value=(None, costs)), \
            patch.object(routed, "_prediction_advantage", wraps=routed._prediction_advantage) as compute:
        actual = model._result([], torch.zeros(2, 7, dtype=torch.long), policies)["route_loss"]
        assert compute.call_count == 2  # one leave-one-out advantage per gate policy
    actual_grads = torch.autograd.grad(actual, (costs, *logits), allow_unused=True)
    torch.testing.assert_close(actual, expected)
    assert actual_grads[0] is expected_grads[0] is None
    for actual_grad, expected_grad in zip(actual_grads[1:], expected_grads[1:]):
        torch.testing.assert_close(actual_grad, expected_grad)
