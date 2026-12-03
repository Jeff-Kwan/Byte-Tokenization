from cuda_runtime.regions import ForwardEntry
from types import SimpleNamespace
import pytest
from cuda_runtime.replay_policy import BucketDemand


def test_fallback_access_does_not_hide_requested_bucket_and_cooldown():
    d = BucketDemand()
    for _ in range(3):
        assert not d.observe(8192)
    assert d.observe(8192)
    d.captured()
    for _ in range(63):
        assert not d.observe(2048)
        d.accessed(8192)
    assert d.observe(2048)
    assert d.victim([8192, 2048]) == 8192
    d.captured()
    assert not d.observe(2048)


def test_admission_requires_recent_repetition_and_lru_breaks_ties():
    d = BucketDemand()
    assert not d.observe('a')
    for i in range(32):
        d.observe(i)
    for _ in range(3):
        assert not d.observe('a')
    assert d.observe('a')
    d.accessed('a')
    d.observe('b'); d.accessed('b')
    assert d.victim(['a', 'b']) == 'a'


@pytest.mark.slow
@pytest.mark.cpu
def test_reward_capacity_evicts_stale_exact_demand_before_recent_fallback(monkeypatch):
    import torch
    from types import SimpleNamespace
    from model.runtime.backbone_graph import RewardGraphs
    cache = RewardGraphs(torch.nn.Linear(1,1), 2, cache_gib=1, cache_policy='bucket')
    cache.graphs.update(large=ForwardEntry(SimpleNamespace(pool=lambda:(1,0)),(),None), small=ForwardEntry(SimpleNamespace(pool=lambda:(2,0)),(),None))
    cache.pool_bytes.update(large=100, small=100)
    cache.pool_shapes.update(large=(1,8192), small=(1,1024))
    cache.demand.observe('small'); cache.demand.accessed('small')
    cache.demand.observe('new'); cache.demand.accessed('large')
    monkeypatch.setattr(torch.cuda,'get_device_properties',lambda _:SimpleNamespace(total_memory=32*2**30))
    monkeypatch.setattr(torch.cuda,'memory_snapshot',lambda:[])
    victims=[]
    def evict(key):
        victims.append(key)
        for mapping in (cache.graphs,cache.pool_bytes,cache.pool_shapes):del mapping[key]
    monkeypatch.setattr(cache,'_evict',evict)
    assert cache._reserve_for(1,2048,'new')
    assert victims == ['large']


@pytest.mark.slow
@pytest.mark.cpu
def test_selected_graph_eviction_only_at_explicit_boundary(monkeypatch):
    import torch
    from model.runtime.region_graph import SelectedGraphs
    cache=SelectedGraphs(None,1,1024)
    from cuda_runtime.regions import TrainingEntry
    from cuda_runtime.lifetime import OwnedReplay
    old=OwnedReplay(lambda x:x);cache.graphs['old']=TrainingEntry(old)
    for _ in range(4):cache.demand.observe('new')
    cache.boundary_eviction.propose('new')
    calls=[];monkeypatch.setattr(torch.cuda,'synchronize',lambda:calls.append('sync'))
    assert cache.graphs['old'].owner is old
    cache.step_boundary()
    assert not cache.graphs and calls==['sync'] and cache.bucket_evictions==1


@pytest.mark.slow
@pytest.mark.cpu
def test_owned_replay_pins_resources_until_autograd_graph_is_released(monkeypatch):
    import gc,weakref,torch
    from cuda_runtime.lifetime import OwnedReplay,BoundaryEviction
    class Resource:pass
    resource=Resource();ref=weakref.ref(resource)
    owner=OwnedReplay(lambda x:x.square(),resources=[resource]);del resource
    x=torch.ones(3,requires_grad=True);y=owner(x)
    assert owner.in_use
    eviction=BoundaryEviction();d=BucketDemand()
    for _ in range(4):d.observe('new')
    graphs={'old':owner};eviction.propose('new')
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    assert not eviction.finish(graphs,d,1)
    y.sum().backward()
    # Even completed backward may be retained by the caller for another backward.
    assert not eviction.finish(graphs,d,1)
    del y;gc.collect()
    assert not owner.in_use
    assert eviction.finish(graphs,d,1)
    del owner;gc.collect();assert ref() is None


@pytest.mark.slow
@pytest.mark.cpu
def test_disabled_training_cache_never_synchronizes_for_eviction(monkeypatch):
    import torch
    from cuda_runtime.lifetime import BoundaryEviction
    d=BucketDemand()
    for _ in range(4):d.observe('new')
    retirement=BoundaryEviction();retirement.propose('new')
    def forbidden(*args,**kwargs):raise AssertionError('disabled cache must not sync')
    monkeypatch.setattr(torch.cuda,'synchronize',forbidden)
    assert not retirement.finish({},d,0)
    assert retirement.pending is None
