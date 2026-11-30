import pytest
import torch

import model.route_dedup as route_dedup
from experiments.policy_graph import PolicyLayoutGraphs


def exercise(device, beta=1., eps=None):
    class Model:
        training = True
        policy_temperature = beta
        route_flip_probability = eps
    runtime = PolicyLayoutGraphs(Model())
    native = torch.linspace(-2, 2, 2 * 137, device=device).reshape(2, 1, 137).requires_grad_()
    available = torch.ones(2, 1, 137, dtype=torch.bool, device=device).expand(2, 8, 137)
    expected_layout = getattr(route_dedup.route_layout, '_torchdynamo_orig_callable', route_dedup.route_layout)
    try:
        for mode in ['sampled', 'sampled', 'sampled', 'known', 'known', 'known', 'threshold']:
            torch.manual_seed(831)
            expected = torch.rand_like(native.expand_as(available)) < (native.detach().expand_as(available) / beta).sigmoid()
            if eps is not None:
                from model.routed import sample_emission_actions
                torch.manual_seed(831)
                expected = sample_emission_actions((native.detach().expand_as(available)/beta).sigmoid(),
                                                  torch.rand_like(native.expand_as(available)),eps)
            if mode == 'threshold':
                expected = (native.detach().expand_as(available) / beta).sigmoid() >= .5
            expected_state = (torch.cuda.get_rng_state() if device == 'cuda' else torch.get_rng_state()).clone()
            known = expected if mode == 'known' else None
            torch.manual_seed(831)
            before = (torch.cuda.get_rng_state() if device == 'cuda' else torch.get_rng_state()).clone()
            policy, first, compact, metadata = runtime(native, available, known,
                .5 if mode == 'threshold' else None)
            after = torch.cuda.get_rng_state() if device == 'cuda' else torch.get_rng_state()
            assert torch.equal(after, expected_state if mode == 'sampled' else before)
            assert torch.equal(policy[1], expected)
            for value, reference in zip((first, compact, metadata), expected_layout(expected)):
                assert torch.equal(value, reference)
            assert policy[0].requires_grad and policy[0].stride(1) == 0
            assert policy[2] is available
            policy[0].sum().backward()
            torch.testing.assert_close(native.grad, torch.full_like(native, 8))
            native.grad = None
        if device == 'cuda':
            assert runtime.hits >= 4 and len(runtime.graphs) == 2
    finally:
        runtime.clear()


@pytest.mark.parametrize('eps', [None, .01])
@pytest.mark.parametrize('beta', [1., 2.5])
def test_policy_layout_preserves_cpu_masks_rng_and_logit_gradients(monkeypatch, beta, eps):
    for name in ['first_occurrences', 'route_layout']:
        fn = getattr(route_dedup, name)
        monkeypatch.setattr(route_dedup, name, getattr(fn, '_torchdynamo_orig_callable', fn))
    exercise('cpu', beta, eps)


@pytest.mark.compile
@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA policy replay')
@pytest.mark.parametrize('eps', [None, .01])
@pytest.mark.parametrize('beta', [1., 2.5])
def test_policy_layout_replay_preserves_cuda_masks_rng_and_logit_gradients(beta, eps):
    exercise('cuda', beta, eps)
