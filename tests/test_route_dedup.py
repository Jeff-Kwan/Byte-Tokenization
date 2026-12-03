import copy

import pytest
import torch

from model.architecture.attention_hierarchy import AttentionHierarchy

pytestmark = [pytest.mark.compile, pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA attention')]


def test_dedup_matches_losses_gradients_and_adamw():
    torch.manual_seed(52)
    original = AttentionHierarchy((1, 1), dim=32, heads=1, post_depth=1).cuda()
    # Feature-dependent logits exercise gate gradients through the fine encoder.
    torch.nn.init.normal_(original.gates[0].weight, std=.05)
    packed = copy.deepcopy(original)
    packed.deduplicate_routes = True
    original.compile_byte_objective()
    packed.compile_byte_objective()
    optimizers = [torch.optim.AdamW(m.parameters(), lr=1e-3) for m in (original, packed)]
    tokens = torch.randint(256, (2, 137), device='cuda')
    base = torch.rand(2, 8, 137, device='cuda') < .25
    partial = base.clone()
    partial[0] = base[0, torch.tensor([0, 0, 0, 1, 1, 2, 2, 2], device='cuda')]
    partial[1] = base[1, torch.tensor([0, 0, 0, 0, 0, 0, 1, 1], device='cuda')]
    identical = base[:, :1].expand_as(base).clone()
    # Includes unequal multiplicities, all-identical, no duplicates, and no emission.
    for masks, unique in ((partial, 5), (identical, 2), (base, 16), (torch.zeros_like(base), 2)):
        results = []
        gradients = []
        for model, optimizer, dedup in zip((original, packed), optimizers, (False, True)):
            optimizer.zero_grad(set_to_none=True)
            result = model(tokens, 8, actions=(masks,), deduplicate=dedup)
            result['loss'].backward()
            results.append(result)
            gradients.append({n: None if p.grad is None else p.grad.clone() for n, p in model.named_parameters()})
        # Kept selected-route contract: training with deduplicate=True goes through the
        # selected-route dedup layout; there is no full-group fallback in training.
        assert results[1]['unique_routes'] == unique
        assert results[1].get('dedup_fallback', False) is False
        # The fallback + full-group path is retained for eval/no-grad: no duplicate
        # benefit must fall back to the ordinary full-group result.
        with torch.no_grad():
            evaluation = packed(tokens, 8, actions=(masks,), deduplicate=True)
        assert evaluation.get('dedup_fallback', False) == (unique == 16)
        for key in ('logits', 'byte_costs', 'byte_loss', 'route_loss', 'loss'):
            torch.testing.assert_close(results[0][key], results[1][key], atol=2e-5, rtol=2e-4)
        for name in gradients[0]:
            a, b = gradients[0][name], gradients[1][name]
            assert (a is None) == (b is None), name
            if a is not None:
                torch.testing.assert_close(a, b, atol=2e-6, rtol=3e-3, msg=name)
        for optimizer in optimizers:
            optimizer.step()
        for (name, a), b in zip(original.named_parameters(), packed.parameters()):
            torch.testing.assert_close(a, b, atol=3e-6, rtol=3e-4, msg=name)
            for key in ('exp_avg', 'exp_avg_sq', 'step'):
                sa, sb = optimizers[0].state[a], optimizers[1].state[b]
                if key in sa:
                    torch.testing.assert_close(sa[key], sb[key], atol=2e-7, rtol=3e-3, msg=name + key)
