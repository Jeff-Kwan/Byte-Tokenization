from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from experiments.backbone_graph import CoarseBackboneGraphs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires a GPU")
def test_coarse_replay_tracks_updates_across_padded_shapes():
    class Scale(torch.nn.Linear):
        calls = 0

        def forward(self, inputs_embeds):
            self.calls += 1
            return SimpleNamespace(last_hidden_state=super().forward(inputs_embeds).tanh())

    torch.manual_seed(11)
    eager = Scale(8, 8).cuda()
    replay = deepcopy(eager)
    cache = CoarseBackboneGraphs(SimpleNamespace(scales=[None, replay]))
    optimizer = torch.optim.SGD([*eager.parameters(), *replay.parameters()], lr=0.1)
    for step, length in enumerate([8, 16, 8, 16, 8, 16]):
        x = torch.randn(2, length, 8, device="cuda", requires_grad=True)
        y = x.detach().clone().requires_grad_()
        previous_calls = replay.calls
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            expected = eager(x).last_hidden_state
            actual = cache(1, y)
        if step >= 4:
            assert replay.calls == previous_calls  # The warmed shape replays without Python.
        torch.testing.assert_close(actual, expected)
        grad = torch.randn_like(expected)
        expected.backward(grad)
        actual.backward(grad)
        torch.testing.assert_close(y.grad, x.grad)
        for p, q in zip(eager.parameters(), replay.parameters(), strict=True):
            torch.testing.assert_close(q.grad, p.grad)
        optimizer.step()
        torch.testing.assert_close(replay.weight, eager.weight)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires a GPU")
def test_hybrid_shapes_share_pool_and_preserve_gradients():
    from experiments.backbone_graph import HybridBackboneGraphs

    eager = torch.nn.Linear(8, 8).cuda()
    replay = deepcopy(eager)
    cache = HybridBackboneGraphs(None)
    optimizer = torch.optim.SGD([*eager.parameters(), *replay.parameters()], lr=.1)
    for length in (8, 16, 8, 16, 8, 16):
        x = torch.randn(2, length, 8, device="cuda", requires_grad=True)
        y = x.detach().clone().requires_grad_()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            expected = eager(x)
            actual = cache("stage", replay, y)
        torch.testing.assert_close(actual, expected)
        gradient = torch.randn_like(expected)
        expected.backward(gradient)
        actual.backward(gradient)
        torch.testing.assert_close(y.grad, x.grad)
        for a, b in zip(eager.parameters(), replay.parameters()):
            torch.testing.assert_close(a.grad, b.grad)
        optimizer.step()
    assert len(cache.graphs["stage"]) == 2
    assert len(cache.pools) == 1
    cache.clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires a GPU")
def test_hybrid_zero_coarse_cache_preserves_byte_replay():
    from experiments.backbone_graph import HybridBackboneGraphs

    class Scale(torch.nn.Linear):
        def forward(self, inputs_embeds):
            return SimpleNamespace(last_hidden_state=super().forward(inputs_embeds))

    cache = HybridBackboneGraphs(None, max_shapes=0)
    for name in ("stem", "gdn_0", "gdn_1", "decoder"):
        convolutional = not name.startswith("gdn_")
        module = (torch.nn.Linear if convolutional else Scale)(8, 8).cuda()
        for _ in range(3):
            x = torch.randn(2, 8, 8, device="cuda", requires_grad=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                expected = module(x) if convolutional else module(inputs_embeds=x).last_hidden_state
                actual = cache(name, module, x, coarse=name == "gdn_1", convolutional=convolutional)
            torch.testing.assert_close(actual, expected)
            actual.sum().backward()
        assert len(cache.graphs[name]) == (0 if name == "gdn_1" else 1)
    cache.clear()
