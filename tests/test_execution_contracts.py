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


def test_parameter_only_grad_query_releases_replay_use():
    x=torch.ones(2,requires_grad=True);w=torch.nn.Parameter(torch.ones(2))
    owner=OwnedReplay(lambda x,w:x*w,(w,))
    y=owner(x)
    torch.autograd.grad(y.sum(),w)
    z=owner(x)  # Completed parameter-only backward must permit reuse.
    torch.autograd.grad(z.sum(),w,retain_graph=True)
    with pytest.raises(RuntimeError,match='unfinished or retained'):owner(x)
    torch.autograd.grad(z.sum(),w);owner(x)


def test_capture_journal_is_scoped_and_restores_hooks(tmp_path,monkeypatch):
    import json
    from collections import OrderedDict
    from types import SimpleNamespace
    from torch.cuda import graphs
    from torch.utils.hooks import RemovableHandle
    from diagnostics.capture_journal import capture_lifetime_journal
    import cuda_runtime.capture as capture
    registries={}
    for event in ('capture_start','capture_end','instantiate','replay_start','replay_end','destroy'):
        registry=OrderedDict();registries[event]=registry
        def register(callback, registry=registry):
            handle=RemovableHandle(registry);registry[handle.id]=callback
            return handle
        monkeypatch.setattr(graphs,'register_graph_'+event+'_hook',register)
    monkeypatch.setattr(torch.cuda,'current_stream',lambda:SimpleNamespace(cuda_stream=7))
    class Graph:
        def pool(self):return (1,2)
    graph=Graph();ref=weakref.ref(graph)
    path=tmp_path/'journal.jsonl'
    with pytest.raises(ValueError),capture_lifetime_journal(path):
        for event,registry in registries.items():
            for callback in list(registry.values()):callback({11,12} if event=='destroy' else graph)
        del graph;gc.collect()
        assert ref() is None  # Installed callbacks do not keep graphs alive.
        assert capture._JOURNAL is not None
        raise ValueError('end scope')
    assert capture._JOURNAL is None and not any(registries.values())
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    assert [row['event'] for row in rows]==['journal_start','capture_begin','capture_end','instantiate','replay_start','replay_end','destroy','journal_end']
    assert rows[-2]['graph_ids']==[11,12]
    assert 'not GPU completion' in rows[0]['replay_end']
