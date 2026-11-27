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


def test_interval_mean_forecasts_start_at_the_next_byte():
    torch.manual_seed(13)
    model = HierarchicalModel(4, 2)
    model.predict = torch.nn.Identity()
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6]])
    routes = torch.tensor([[[False, True, False, False, True, False], [False] * 6]])
    embedding = model.fine.embeddings
    # Isolate interval pooling and forecast alignment from sequence mixing.
    for scale in (model.fine, model.coarse):
        scale.layers = torch.nn.ModuleList()
        scale.norm = torch.nn.Identity()
    with torch.no_grad():
        # Make epsilon significant so RMSNorm(sum) and RMSNorm(mean) differ.
        embedding.weight.mul_(1e-3)
        hidden = embedding(tokens)[0]
        first = model.pool_norm(hidden[:2].mean(0))
        second = model.pool_norm(hidden[2:5].mean(0))
        prior = model.initial_prediction
        emitted = torch.stack((prior, prior, first, first, first, second))
        context = torch.stack((emitted, prior.expand_as(emitted)))
        past = torch.cat((torch.zeros_like(hidden[:1]), hidden[:-1])).expand_as(context)
        scores = model.readout(torch.cat((context, past), -1))
        expected = -scores.log_softmax(-1).gather(-1, tokens.expand(2, -1)[..., None]).squeeze(-1)
        result = model(tokens, group_size=2, actions=routes)
    torch.testing.assert_close(result["byte_costs"][0], expected)
    # Two predictions on the first route, zero on the empty route.
    torch.testing.assert_close(result["coarse_loss"], ((prior - first).abs().mean()
                                                      + (first - second).abs().mean()) / 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="upstream kernels require an accelerator")
def test_third_scale_changes_logits_only_after_a_nested_emission():
    from model.hierarchy import StackedHierarchy

    torch.manual_seed(17)
    model = StackedHierarchy(128, 32, "2-2-2").cuda().eval()
    x = torch.tensor([[1, 2, 3, 4, 5, 6]], device="cuda")
    lower = torch.tensor([[[False, True, False, True, False, True]]], device="cuda").expand(1, 2, 6)
    upper = torch.zeros_like(lower)
    upper[0, 0, 3] = True
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(x, 2, actions=lower, upper_actions=upper)
    assert torch.equal(out["upper_actions"], upper)
    costs = out["byte_costs"][0]
    torch.testing.assert_close(costs[0, :4], costs[1, :4])
    assert not torch.equal(costs[0, 4:], costs[1, 4:])


def test_every_scale_and_baseline_uses_the_full_residual_block():
    from fla.models.gated_deltanet.modeling_gated_deltanet import GatedDeltaNetBlock, GatedDeltaNetForCausalLM
    from model.gdn import make_byte_model
    from model.hierarchy import StackedHierarchy

    baseline = make_byte_model(128, 32, 6)
    assert type(baseline) is GatedDeltaNetForCausalLM
    for layout in ("3-3", "2-2-2"):
        model = StackedHierarchy(128, 32, layout)
        assert [len(scale.layers) for scale in model.scales] == list(map(int, layout.split("-")))
        for stack in [baseline.model, *model.scales]:
            assert all(type(layer) is GatedDeltaNetBlock for layer in stack.layers)
