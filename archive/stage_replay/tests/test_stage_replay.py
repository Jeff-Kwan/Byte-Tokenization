import pytest
import torch
from model.attention_hierarchy import AttentionHierarchy
from experiments.backbone_graph import AttentionBackboneGraphs
pytestmark=pytest.mark.compile

@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA graph replay')
def test_attention_replay_changed_shapes_and_updated_weights():
    torch.manual_seed(1234)
    m = AttentionHierarchy((1, 1)).cuda()
    graphs = AttentionBackboneGraphs(m, 2, reward_cache_policy="bucket")
    optimizer = torch.optim.SGD(m.stages[1].parameters(), lr=.001)
    # Capture both shapes, then revisit each after weight updates and mask replacement.
    for length in (128, 128, 256, 256, 128):
        if 1 in graphs.stage_bucket_demands:graphs.stage_bucket_demands[1].clock+=64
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
