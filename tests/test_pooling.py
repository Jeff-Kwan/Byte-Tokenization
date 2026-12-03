import argparse
import pytest
import torch

from model.architecture.pooling import (POOLING_METHODS, FlexMeanQueryAttentionPool, MeanPool,
                           MeanQueryAttentionPool)


@pytest.mark.parametrize("native_routes", [1, 2])
def test_mean_pool_matches_interval_means(native_routes):
    torch.manual_seed(7)
    x = torch.randn(1, native_routes, 6, 4, requires_grad=True)
    ends = torch.tensor([[[0, 1, 5], [0, 3, 3]]])
    actual = MeanPool(4)(x, ends)
    expected = torch.stack((torch.stack((x[0, 0, 0], x[0, 0, 1:5].mean(0))),
                            torch.stack((x[0, 1 % native_routes, :3].mean(0),
                                         x[0, 1 % native_routes, :0].sum(0)))))[None]
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(expected)
    torch.testing.assert_close(torch.autograd.grad(actual, x, grad)[0],
                               torch.autograd.grad(expected, x, grad)[0])


def test_registry_is_flex_default_plus_mean_control_only():
    assert set(POOLING_METHODS) == {"mean-query-flex", "mean"}
    assert POOLING_METHODS["mean-query-flex"] is FlexMeanQueryAttentionPool
    assert POOLING_METHODS["mean"] is MeanPool
    # The flex implementation keeps the native mean-query oracle as its parent.
    assert issubclass(FlexMeanQueryAttentionPool, MeanQueryAttentionPool)


def test_default_pooling_resolves_to_flex_and_explicit_mean_is_control():
    from experiments.tools.experiment import models
    base = dict(layers_per_scale=[[1, 2]], width=32, head_dim=16, coarse_width=64,
                post_fine_layers=0, attention_window=32, lambda_byte=1.,
                lambda_route=1.)
    default_model = next(iter(models(argparse.Namespace(**base), torch.device('cpu')).values()))
    assert isinstance(default_model.pooling[0], FlexMeanQueryAttentionPool)
    mean_base = dict(base); mean_base.pop('coarse_width')
    mean_model = next(iter(models(argparse.Namespace(**mean_base, pooling="mean"),
                                  torch.device('cpu')).values()))
    assert isinstance(mean_model.pooling[0], MeanPool)
