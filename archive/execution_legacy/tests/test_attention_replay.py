import pytest
import torch
from model.attention_hierarchy import AttentionHierarchy
from experiments.backbone_graph import AttentionBackboneGraphs

pytestmark = pytest.mark.compile


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA graph replay')
def test_attention_replay_changed_shapes_and_updated_weights():
    torch.manual_seed(1234)
    m = AttentionHierarchy((1, 1)).cuda()
    graphs = AttentionBackboneGraphs(m, 2, reward_cache_policy="retained")
    optimizer = torch.optim.SGD(m.stages[1].parameters(), lr=.001)
    # Capture both shapes, then revisit each after weight updates and mask replacement.
    for length in (128, 128, 256, 256, 128):
        x = torch.randn(2, length, 64, device='cuda', requires_grad=True)
        dy = torch.randn_like(x)
        m.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            y = graphs(1, x)
        y.backward(dy)
        actual = y.detach().clone()
        grads = [x.grad.clone(), *[p.grad.clone() for p in m.stages[1].parameters()]]
        m.zero_grad(set_to_none=True); x.grad = None
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            ref = m.stages[1](x)
        ref.backward(dy)
        torch.testing.assert_close(actual, ref, atol=.02, rtol=.02)
        for a, b in zip(grads, [x.grad, *[p.grad for p in m.stages[1].parameters()]]):
            torch.testing.assert_close(a, b, atol=.03, rtol=.03)
        optimizer.step()
    assert len(graphs._graphs[1]) == 2
    assert all(len(g.attention_resources) == 1 for g in graphs._graphs[1].values())
    graphs.clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay")
def test_replay_cache_is_bounded_and_never_evicts():
    torch.manual_seed(0)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.stages = torch.nn.ModuleList([torch.nn.Linear(8, 8)])

    model = Model().cuda()
    graphs = AttentionBackboneGraphs(model, 1, reward_cache_policy="retained")
    first = torch.randn(2, 16, 8, device="cuda", requires_grad=True)
    second = torch.randn(2, 24, 8, device="cuda", requires_grad=True)

    def step(x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = graphs(0, x)
        out.sum().backward()
        return out

    step(first)
    step(first)
    cached = list(graphs._graphs[0])
    assert len(cached) == 1
    # A second shape recurs while the cache is full: fall back to the compiled
    # path and keep the first graph instead of evicting it.
    step(second)
    out = step(second)
    assert out.shape == (2, 24, 8)
    assert list(graphs._graphs[0]) == cached
    # The original shape still replays from its kept graph.
    step(first)
    assert list(graphs._graphs[0]) == cached
    graphs.clear()
    assert len(graphs._graphs[0]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA graph replay')
def test_post_replay_gradients_and_adamw():
    import copy
    torch.manual_seed(61)
    model = AttentionHierarchy((1, 2), post_depth=1).cuda()
    reference = copy.deepcopy(model)
    graphs = AttentionBackboneGraphs(model, 0, post_replay=True)  # Fine/post capture survive coarse-cache=0.
    modules = [m.post for m in (model, reference)]
    optimizers = [torch.optim.AdamW(m.parameters(), lr=1e-3) for m in modules]
    for length in (128, 128, 256, 256, 128):
        inputs = torch.randn(4, length, 64, device='cuda')
        dy = torch.randn_like(inputs)
        grads, outputs = [], []
        for i, (module, optimizer) in enumerate(zip(modules, optimizers)):
            optimizer.zero_grad(set_to_none=True)
            x = inputs.clone().requires_grad_()
            with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
                out = graphs.post(x) if i == 0 else module(x)
            out.backward(dy)
            outputs.append(out.detach().clone())
            grads.append([x.grad.clone(), *[p.grad.clone() for p in module.parameters()]])
        torch.testing.assert_close(outputs[0], outputs[1], atol=2e-5, rtol=2e-5)
        for a, b in zip(*grads):
            torch.testing.assert_close(a, b, atol=2e-4, rtol=2e-3)
        for optimizer in optimizers:
            optimizer.step()
        for a, b in zip(modules[0].parameters(), modules[1].parameters()):
            torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-4)
            for key in ('step', 'exp_avg', 'exp_avg_sq'):
                torch.testing.assert_close(optimizers[0].state[a][key], optimizers[1].state[b][key],
                                           atol=2e-4, rtol=2e-3)
    assert len(graphs._graphs[graphs.post_index]) == 1
    assert len(graphs._graphs[1]) == 0
    model.eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        result = graphs.post(inputs)
        eager = modules[0](inputs)
    torch.testing.assert_close(result, eager)
    graphs.clear()
