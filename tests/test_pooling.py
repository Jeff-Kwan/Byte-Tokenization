import pytest
import torch

from model.pooling import ChannelWiseAttentionPool, MeanPool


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


@pytest.mark.parametrize("native_routes", [1, 2])
def test_channel_attention_matches_interval_softmax(native_routes):
    torch.manual_seed(7)
    pool = ChannelWiseAttentionPool(4).double()
    x = torch.randn(1, native_routes, 6, 4, dtype=torch.double, requires_grad=True)
    ends = torch.tensor([[[0, 1, 5], [0, 3, 3]]])
    actual = pool(x, ends)
    rows = []
    for route, offsets in enumerate(ends[0]):
        intervals = []
        for start, stop in zip(offsets[:-1], offsets[1:]):
            segment = x[0, route % native_routes, start:stop]
            intervals.append((pool.attention(segment).softmax(0) * pool.value(segment)).sum(0))
        rows.append(torch.stack(intervals))
    expected = torch.stack(rows)[None]
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(expected)
    params = (x, *pool.parameters())
    for a, b in zip(torch.autograd.grad(actual, params, grad), torch.autograd.grad(expected, params, grad)):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize('kind', ['mean', 'projected-residual-attention', 'projected-attention-only'])
def test_prepared_pooling_matches_outputs_and_gradients(kind):
    from model.pooling import POOLING_METHODS
    torch.manual_seed(28)
    pool = POOLING_METHODS[kind](4).double()
    hidden = torch.randn(2, 1, 7, 4, dtype=torch.double, requires_grad=True)
    rows = torch.tensor([1, 0, 1])
    ends = torch.tensor([[[0, 1, 5, 5]], [[0, 2, 4, 7]], [[0, 3, 3, 6]]])
    ordinary = pool(hidden, ends, rows=rows)
    prepared = pool.prepare(hidden)
    if isinstance(prepared, torch.Tensor):
        prepared = (prepared,)
    shared = pool.forward_prepared(prepared, ends, rows=rows)
    torch.testing.assert_close(shared, ordinary)
    weight = torch.randn_like(ordinary)
    inputs = (hidden, *pool.parameters())
    ga = torch.autograd.grad(ordinary, inputs, weight)
    gb = torch.autograd.grad(shared, inputs, weight)
    for a, b in zip(ga, gb):
        torch.testing.assert_close(a, b)
