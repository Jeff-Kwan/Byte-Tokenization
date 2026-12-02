"""CPU controls for co-modulation math, gradients and causal alignment."""
import argparse
import copy
import pytest
import torch
from model.scale_integration import CoModulationFusion, make_scale_integration


def reference(module, fine, coarse, closed):
    # Explicit per-position reference, independent of production gather/broadcast.
    fine = module.fine_project(module.skip_norm(fine))
    coarse = module.coarse_project(module.coarse_norm(coarse))
    batches = []
    for b in range(closed.size(0)):
        routes = []
        for r in range(closed.size(1)):
            positions = []
            for t in range(closed.size(2)):
                patch = int(closed[b, r, :t+1].sum()) - 1
                u = coarse[b, r, patch] if patch >= 0 else coarse.new_zeros(fine.size(-1))
                u1, u2 = u.chunk(2)
                v1, v2 = fine[b, 0, t].chunk(2)
                positions.append((1 + u1) * v1 + (1 + v2) * u2)
            routes.append(torch.stack(positions))
        batches.append(torch.stack(routes))
    return torch.stack(batches)


@pytest.mark.parametrize('coarse_width', [4, 6])
def test_formula_and_own_gradients_with_shared_fine_routes(coarse_width):
    torch.manual_seed(8)
    module = CoModulationFusion(4, coarse_width).double()
    other = copy.deepcopy(module)
    fine = torch.randn(2, 1, 7, 4, dtype=torch.float64, requires_grad=True)
    coarse = torch.randn(2, 3, 2, coarse_width, dtype=torch.float64, requires_grad=True)
    x = fine.detach().clone().requires_grad_()
    c = coarse.detach().clone().requires_grad_()
    closed = torch.zeros(2, 3, 7, dtype=torch.bool)
    closed[..., 1] = True
    closed[..., 5] = True
    actual, expected = module(fine, coarse, closed), reference(other, x, c, closed)
    torch.testing.assert_close(actual, expected)
    cotangent = torch.randn_like(actual)
    ga = torch.autograd.grad((actual * cotangent).sum(), (fine, coarse, *module.parameters()))
    gb = torch.autograd.grad((expected * cotangent).sum(), (x, c, *other.parameters()))
    for a, b in zip(ga, gb):
        torch.testing.assert_close(a, b)


def test_causality_empty_and_ablated_context():
    torch.manual_seed(9)
    module = make_scale_integration(4, 'co-modulation', 6)
    fine = torch.randn(1, 1, 7, 4)
    coarse = torch.randn(1, 3, 2, 6)
    closed = torch.zeros(1, 3, 7, dtype=torch.bool)
    closed[..., 1] = True
    closed[..., 5] = True
    output = module(fine, coarse, closed)
    changed = coarse.clone()
    changed[:, :, 1] += 10
    torch.testing.assert_close(output[..., :5, :], module(fine, changed, closed)[..., :5, :])
    neutral = module.fine_project(module.skip_norm(fine)).chunk(2, -1)[0].expand(1, 3, 7, 4)
    torch.testing.assert_close(output[..., :1, :], neutral[..., :1, :])
    torch.testing.assert_close(module(fine, coarse, closed, ablate=True), neutral)
    torch.testing.assert_close(module(fine, coarse[:, :, :0], torch.zeros_like(closed)), neutral)


def test_fullgraph_trace_with_variable_and_empty_shapes():
    # CPU Dynamo tracing only; no GPU compilation while training is active.
    module = CoModulationFusion(4, 6)
    compiled = torch.compile(module, backend='eager', fullgraph=True, dynamic=True)
    for length, patches in [(7, 2), (11, 3), (5, 0)]:
        fine = torch.randn(1, 1, length, 4)
        coarse = torch.randn(1, 2, patches, 6)
        closed = torch.zeros(1, 2, length, dtype=torch.bool)
        if patches:
            closed[..., -patches:] = True
        torch.testing.assert_close(compiled(fine, coarse, closed), module(fine, coarse, closed))


@pytest.mark.parametrize('scales', [2, 3])
def test_model_factory_selects_both_fusion_levels(scales):
    from experiments.experiment import models
    config = argparse.Namespace(layers_per_scale=[[1] * scales], width=8, head_dim=4,
        scale_widths=[8, 12, 16][:scales], scale_integration='co-modulation',
        lambda_byte=1., lambda_route=1., pooling='projected-residual-attention',
        compile=False, fused_regions=False)
    model = next(iter(models(config, torch.device('cpu')).values()))
    assert isinstance(model.merge, CoModulationFusion)
    assert model.merge.coarse_project.in_features == 12
    if scales == 3:
        assert isinstance(model.middle_merge, CoModulationFusion)
        assert model.middle_merge.coarse_project.in_features == 16
        assert model.middle_merge.fine_project.out_features == 24
