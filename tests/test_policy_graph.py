import pytest
import torch

import model.runtime.route_dedup as route_dedup
from model.runtime.policy_graph import PolicyLayoutGraphs


def exercise(device):
    class Model:
        training = True
    runtime = PolicyLayoutGraphs(Model(),max_shapes=3)
    # This fixture tests each mode's capture, not the production 64-call
    # cooldown (covered independently by the CPU scheduler controls).
    runtime.demand.cooldown = 0
    native = torch.linspace(-2, 2, 2 * 137, device=device).reshape(2, 1, 137).requires_grad_()
    available = torch.ones(2, 1, 137, dtype=torch.bool, device=device).expand(2, 8, 137)
    expected_layout = getattr(route_dedup.route_layout, '_torchdynamo_orig_callable', route_dedup.route_layout)
    try:
        for mode in ['sampled']*3+['known']*3+['threshold']*3:
            torch.manual_seed(831)
            expected = torch.rand_like(native.expand_as(available)) < native.detach().expand_as(available).sigmoid()
            if mode == 'threshold':
                expected = native.detach().expand_as(available).sigmoid() >= .5
            expected_state = (torch.cuda.get_rng_state() if device == 'cuda' else torch.get_rng_state()).clone()
            known = expected if mode == 'known' else None
            torch.manual_seed(831)
            before = (torch.cuda.get_rng_state() if device == 'cuda' else torch.get_rng_state()).clone()
            planned = runtime(native, available, known,
                .5 if mode == 'threshold' else None)
            policy,first,compact,metadata=planned.policy,planned.first,planned.compact,planned.metadata
            after = torch.cuda.get_rng_state() if device == 'cuda' else torch.get_rng_state()
            assert torch.equal(after, expected_state if mode == 'sampled' else before)
            assert torch.equal(policy[1], expected)
            assert planned.rejected is None
            assert torch.equal(planned.execution_masks,expected)
            for value, reference in zip((first, compact, metadata), expected_layout(expected)):
                assert torch.equal(value, reference)
            assert policy[0].requires_grad and policy[0].stride(1) == 0
            assert policy[2] is available
            policy[0].sum().backward()
            torch.testing.assert_close(native.grad, torch.full_like(native, 8))
            native.grad = None
        if device == 'cuda':
            # Policy hits include the first execution after capture. Both
            # sampled, known and threshold modes each contribute two hits.
            assert runtime.hits == 6, runtime.hits
            assert runtime.cache.captures == 3
            assert len(runtime.graphs) == 3
    finally:
        runtime.clear()


def test_policy_layout_preserves_cpu_masks_rng_and_logit_gradients(monkeypatch):
    for name in ['first_occurrences', 'route_layout']:
        fn = getattr(route_dedup, name)
        monkeypatch.setattr(route_dedup, name, getattr(fn, '_torchdynamo_orig_callable', fn))
    exercise('cpu')


def test_policy_default_cooldown_does_not_readmit_another_mode_early():
    class Model:
        training=True
    runtime=PolicyLayoutGraphs(Model())
    assert runtime.demand.cooldown==64
    assert not runtime.cache.observe('sampled')
    assert runtime.cache.observe('sampled')
    runtime.cache.captured()
    for _ in range(63):
        assert not runtime.cache.observe('known')
    assert runtime.cache.observe('known')


@pytest.mark.parametrize('mode',['sampled','known','threshold'])
def test_ceiling_and_layout_keep_original_actions_and_single_layout(monkeypatch,mode):
    class Model:
        training=True
        emission_ceiling=.5
    native=torch.tensor([[[-5.,-5.,-5.,-5.,-5.,-5.,-5.,-5.]],
                         [[5.,5.,5.,5.,5.,5.,5.,5.]]],requires_grad=True)
    available=torch.ones(2,1,8,dtype=torch.bool).expand(2,3,8)
    known=torch.zeros_like(available);known[0,:,::4]=True;known[1]=True
    calls=[];original=getattr(route_dedup.route_layout,'_torchdynamo_orig_callable',route_dedup.route_layout)
    def once(masks,deduplicate):
        calls.append(masks.clone())
        return original(masks,deduplicate)
    monkeypatch.setattr(route_dedup,'route_layout',once)
    torch.manual_seed(19);before=torch.get_rng_state()
    expected=(known if mode=='known' else native.detach().expand_as(available).sigmoid()>=.5
              if mode=='threshold' else torch.rand_like(native.expand_as(available))<native.detach().sigmoid())
    after=torch.get_rng_state();torch.set_rng_state(before)
    out=PolicyLayoutGraphs(Model(),0)(native,available,known if mode=='known' else None,
                                    .5 if mode=='threshold' else None)
    assert torch.equal(torch.get_rng_state(),after)
    assert len(calls)==1
    assert torch.equal(out.policy[1],expected)
    assert out.rejected.tolist()==[False,True]
    execution=expected.clone();execution[1]=False
    assert torch.equal(out.execution_masks,execution) and torch.equal(calls[0],execution)
    for actual,reference in zip((out.first,out.compact,out.metadata),original(execution,True)):
        torch.testing.assert_close(actual,reference)
    out.policy[0].sum().backward()
    torch.testing.assert_close(native.grad,torch.full_like(native,3.))


@pytest.mark.compile
@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA policy replay')
def test_policy_layout_replay_preserves_cuda_masks_rng_and_logit_gradients():
    exercise('cuda')
