"""Generic replay contracts without architecture or objective dependencies."""
import gc
import weakref
import pytest
import torch
from cuda_runtime.cache import ReplayCache
from cuda_runtime.lifetime import OwnedReplay
from cuda_runtime.staging import OutputRegistry,retire_dependents,BorrowedInputs


def test_owned_buffers_reject_overlap_and_retained_backward():
    owner=OwnedReplay(lambda x:x.square())
    x=torch.ones(3,requires_grad=True)
    y=owner(x)
    with pytest.raises(RuntimeError,match='unfinished or retained'):owner(x)
    y.sum().backward(retain_graph=True)
    with pytest.raises(RuntimeError,match='unfinished or retained'):owner(x)
    y.sum().backward()  # Completing backward releases saved buffer use.
    z=owner(x);z.sum().backward()
    del y,z;gc.collect()
    assert not owner.in_use


def test_registry_requires_published_tensor_and_complete_metadata():
    owner=OwnedReplay(lambda x:x)
    registry=OutputRegistry();x=torch.arange(16.).view(4,4)
    registry.publish(x,owner,'hidden')
    assert registry.borrow((x,))[0].owner is owner
    key=registry.borrow((x,))[0].key
    assert registry.borrow((x.detach(),))[0].key==key
    assert registry.borrow((x.view_as(x),x[:,1:],x.clone()))=={}
    registry.clear();assert registry.borrow((x,))=={}
    registry.publish(x,owner,'hidden')
    assert registry.borrow((x,))[0].key==key  # No execution marker in keys.
    x.transpose_(0,1)
    assert registry.borrow((x,))=={}


def test_registry_never_matches_unrelated_empty_storage_by_zero_pointer():
    owner=OwnedReplay(lambda x:x)
    registry=OutputRegistry()
    source=torch.empty(0);other=torch.empty(0)
    assert source.data_ptr()==other.data_ptr()==0
    registry.publish(source,owner,'empty')
    assert registry.borrow((source,))[0].owner is owner
    assert registry.borrow((other,))=={}
    assert registry.borrow((source.detach(),))=={}  # No pointer-only empty aliases.


def test_borrowed_contract_checks_before_replay_can_overwrite_producer():
    producer=OwnedReplay(lambda x:x)
    source=torch.ones(2,2,requires_grad=True)
    registry=OutputRegistry();registry.publish(source,producer,'fine')
    captured=source.detach()  # Capture's gradient flag differs from publication.
    bindings=registry.borrow((captured,))
    calls=[]
    def replay(value):
        # Model make_graphed_callables' staging rule: a different pointer copies
        # into its static sample, which aliases producer-owned source storage.
        calls.append(True)
        if value.data_ptr()!=captured.data_ptr():captured.copy_(value)
        return captured*2
    consumer=OwnedReplay(replay,input_contract=BorrowedInputs.capture((captured,),bindings))
    torch.testing.assert_close(consumer(captured.detach()),torch.full((2,2),2.))
    assert len(calls)==1
    for invalid in (torch.full((2,2),7.),captured.t(),captured[:1],source,
                    captured.view(torch.int32)):
        with pytest.raises(RuntimeError,match='borrowed replay input'):
            consumer(invalid)
        torch.testing.assert_close(source,torch.ones_like(source))
        assert len(calls)==1
    with pytest.raises(RuntimeError,match='input count'):
        consumer()
    with pytest.raises(RuntimeError,match='input count'):
        consumer(captured,torch.ones(1))
    assert len(calls)==1


def test_borrowed_empty_contract_uses_storage_identity_not_only_pointer():
    source=torch.empty(0)
    contract=BorrowedInputs.capture((source,),{0:None})
    contract.check((source.detach(),))
    with pytest.raises(RuntimeError,match='borrowed replay input'):
        contract.check((torch.empty(0),))


@pytest.mark.slow
@pytest.mark.cpu
def test_capture_helper_installs_borrow_guard_before_graphed_staging(monkeypatch):
    from cuda_runtime.capture import capture_autograd
    monkeypatch.setattr('cuda_runtime.backend_lifetime.install_backend_lifetime_guards',lambda:None)
    source=torch.ones(2)
    producer=OwnedReplay(lambda x:x)
    registry=OutputRegistry();registry.publish(source,producer,'fine')
    calls=[]
    def make_graphed(function,static,**kwargs):
        def replay(*actual):
            calls.append(True)
            for destination,value in zip(static,actual):
                if destination.data_ptr()!=value.data_ptr():destination.copy_(value)
            return function(*static)
        return replay
    monkeypatch.setattr(torch.cuda,'make_graphed_callables',make_graphed)
    replay=capture_autograd(torch.nn.Identity(),(source,),registry.borrow((source,)),dtype=None)
    replay(source.detach())
    with pytest.raises(RuntimeError,match='borrowed replay input'):
        replay(torch.full_like(source,7))
    torch.testing.assert_close(source,torch.ones_like(source))
    assert len(calls)==1


def test_registry_and_history_do_not_retain_retired_producers():
    registry=OutputRegistry();x=torch.ones(3)
    owner=OwnedReplay(lambda x:x);ref=weakref.ref(owner)
    registry.publish(x,owner,0)
    demand=ReplayCache(1);demand.observe(registry.borrow((x,))[0].key)
    registry.clear();del owner;gc.collect()
    assert ref() is None


@pytest.mark.slow
@pytest.mark.cpu
def test_dependent_retirement_and_reset_respect_live_uses(monkeypatch):
    calls=[];monkeypatch.setattr(torch.cuda,'synchronize',lambda:calls.append('sync'))
    producer=OwnedReplay(lambda x:x)
    consumer=OwnedReplay(lambda x:x.square());consumer.producers=(producer,)
    cache=ReplayCache(1);cache.entries['consumer']=consumer
    held=consumer(torch.ones(2,requires_grad=True))
    assert retire_dependents(cache.entries,set(),cache.demand)==0
    held.sum().backward();del held;gc.collect()
    assert retire_dependents(cache.entries,set(),cache.demand)==1
    assert calls==['sync']
    cache.reset();assert not cache.entries and cache.demand.clock==0


@pytest.mark.slow
@pytest.mark.cpu
def test_noisy_multidimensional_demand_preserves_cooldown_and_revisits(monkeypatch):
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    cache=ReplayCache(2)
    # Deterministic noisy gradual crossings, then a different held regime.
    demands=[]
    for left,right in [(2,5),(5,1),(1,5),(5,3)]:
        demands.extend((round(left+(right-left)*i/79)+(1 if i%17==0 else 0),1+i%2) for i in range(80))
    demands.extend([(3,1)]*70)
    captured=[];compatible=0
    for request in demands:
        admit=cache.observe(request)
        key=cache.resolve(request,admit,signature=lambda k:(),minimum=request,
                          capacity=lambda k:k,cost=lambda k:k[0]*k[1])
        compatible+=key!=request
        if key not in cache.entries and admit and len(cache.entries)<cache.limit:
            cache.captured();cache.entries[key]=(object(),);captured.append(cache.demand.clock)
        if key in cache.entries:cache.accessed(key)
        cache.finish()
    assert all(b-a>=64 for a,b in zip(captured,captured[1:]))
    assert len(captured)>=4 and cache.retirement.evictions>0 and compatible>0
    assert (3,1) in cache.entries


def test_frozen_producer_cannot_overwrite_live_borrowed_input():
    producer=OwnedReplay(lambda x:x)
    weight=torch.nn.Parameter(torch.ones(3))
    consumer=OwnedReplay(lambda x,w:x*w,(weight,))
    consumer.producers=(producer,)
    x=torch.ones(3);value=producer(x)
    result=consumer(value)
    with pytest.raises(RuntimeError,match='unfinished or retained'):producer(x)
    result.sum().backward(retain_graph=True)
    with pytest.raises(RuntimeError,match='unfinished or retained'):producer(x)
    result.sum().backward();producer(x)


def test_reset_does_not_destroy_resources_needed_by_backward():
    class Resource:pass
    resource=Resource();ref=weakref.ref(resource)
    owner=OwnedReplay(lambda x:x.square(),resources=(resource,))
    cache=ReplayCache(1);cache.entries['held']=(owner,)
    x=torch.ones(3,requires_grad=True);result=owner(x)
    cache.reset();del owner,resource;gc.collect()
    assert ref() is not None
    result.sum().backward();torch.testing.assert_close(x.grad,torch.full_like(x,2))
    del result;gc.collect();assert ref() is None


@pytest.mark.compile
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA replay')
@pytest.mark.gpu_smoke
def test_captured_borrowers_protect_retained_backward_and_reuse():
    from cuda_runtime.capture import capture_autograd
    torch.manual_seed(29)
    source=torch.nn.Linear(8,8).cuda()
    target=torch.nn.Linear(8,4).cuda()
    x=torch.randn(2,8,device='cuda',requires_grad=True)
    producer=capture_autograd(source,(x,))
    with torch.autocast('cuda',dtype=torch.bfloat16):value=producer(x)
    registry=OutputRegistry();registry.publish(value,producer,0)
    consumer=capture_autograd(target,(value,),registry.borrow((value,)))
    with torch.autocast('cuda',dtype=torch.bfloat16):result=consumer(value)
    with pytest.raises(RuntimeError,match='unfinished or retained'):producer(x)
    result.square().sum().backward(retain_graph=True)
    with pytest.raises(RuntimeError,match='unfinished or retained'):producer(x)
    result.square().sum().backward()
    with torch.autocast('cuda',dtype=torch.bfloat16):again=producer(x)
    again.sum().backward()
    with torch.autocast('cuda',dtype=torch.bfloat16):probe=producer(x)
    torch.autograd.grad(probe.sum(),source.weight)
    with torch.autocast('cuda',dtype=torch.bfloat16):after=producer(x)
    after.sum().backward()
    del result,value,again,probe,after
    torch.cuda.synchronize()


def test_parameter_only_grad_query_releases_replay_use():
    x=torch.ones(2,requires_grad=True);w=torch.nn.Parameter(torch.ones(2))
    owner=OwnedReplay(lambda x,w:x*w,(w,))
    y=owner(x)
    torch.autograd.grad(y.sum(),w)
    z=owner(x)  # Completed parameter-only backward must permit reuse.
    torch.autograd.grad(z.sum(),w,retain_graph=True)
    with pytest.raises(RuntimeError,match='unfinished or retained'):owner(x)
    torch.autograd.grad(z.sum(),w);owner(x)
