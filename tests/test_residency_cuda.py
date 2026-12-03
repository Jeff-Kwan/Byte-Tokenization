"""Deterministic own-gradient/AdamW control for the shared execution contracts."""
import copy
import pytest
import torch
from cuda_runtime.cache import ReplayCache
from cuda_runtime.capture import capture_autograd
from cuda_runtime.residency import ResidencyManager
from cuda_runtime.spec import Resources
from cuda_runtime.staging import OutputRegistry,binding_key

pytestmark=[pytest.mark.compile,pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA replay')]


@pytest.mark.gpu_smoke
def test_fp32_own_gradients_and_optimizer_are_bitwise_equal_after_reclamation():
    torch.manual_seed(47);torch.set_num_threads(1)
    tf32=torch.backends.cuda.matmul.allow_tf32;torch.backends.cuda.matmul.allow_tf32=False
    native=torch.nn.Sequential(torch.nn.Sequential(torch.nn.Linear(8,16,bias=False),torch.nn.SiLU()),torch.nn.Linear(16,8,bias=False)).cuda()
    fast=copy.deepcopy(native);opts=[torch.optim.AdamW(m.parameters(),lr=.0001,weight_decay=.1,foreach=False) for m in (native,fast)]
    manager=ResidencyManager();registry=OutputRegistry();caches=[]
    for level in range(2):
        cache=ReplayCache(2,admission_hits=2);cache.demand.cooldown=0;caches.append(cache)
        def release(key,cache=cache):del cache.entries[key];cache.demand.forget(key)
        def resources(owner):return Resources(owner,owner.producers,owner.static_tensors)
        manager.register(cache,f'level{level}',lambda key:key[0],release,resources=resources,
                         features=lambda s:(*s,s[0]*s[1]),dependencies=() if level==0 else ('level0',))
    def dispatch(level,value):
        cache=caches[level];borrowed=registry.borrow((value,)) if level else {}
        shape=tuple(value.shape[:2]);key=(shape,binding_key(borrowed))
        cache.describe(key,shape,semantic=(bool(borrowed),));admit=cache.observe(key)
        key=cache.resolve(key,admit,enabled=cache.replay_allowed)
        if cache.replay_allowed and key not in cache.entries and admit and len(cache.entries)<cache.limit and cache.allow_capture(key):
            began=cache.captured();cache.entries[key]=capture_autograd(fast[level],(value,),borrowed,dtype=None);cache.capture_finished(began)
        if cache.replay_allowed and key in cache.entries:
            cache.accessed(key);output=cache.entries[key](value)
            if level==0:registry.publish(output,cache.entries[key],0)
            return output
        return fast[level](value)
    try:
        for case,shape in enumerate([(2,8,8)]*8+[(3,12,8)]*8+[(2,8,8)]*8):
            registry.clear();x=torch.randn(shape,device='cuda')
            for opt in opts:opt.zero_grad(set_to_none=True)
            expected=native(x).square().mean();manager.begin_step()
            hidden=dispatch(0,x);actual=dispatch(1,hidden).square().mean()
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            expected.backward();actual.backward()
            for p,q in zip(native.parameters(),fast.parameters()):
                assert (p.grad is None)==(q.grad is None)
                torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0)
            for opt in opts:opt.step()
            for p,q in zip(native.parameters(),fast.parameters()):
                torch.testing.assert_close(p,q,rtol=0,atol=0)
                for field in ('step','exp_avg','exp_avg_sq'):torch.testing.assert_close(opts[0].state[p][field],opts[1].state[q][field],rtol=0,atol=0)
            del expected,actual,hidden;manager.end_step()
            for cache in caches:cache.finish()
            if case in (7,15):
                registry.clear();manager._refresh();manager.ensure(manager._available(exact=True)+2**30,required=False)
        assert manager.reclaims>0 and all(cache.replays>0 for cache in caches)
    finally:
        torch.cuda.synchronize();registry.clear()
        for cache in caches:cache.reset()
        torch.backends.cuda.matmul.allow_tf32=tf32
