from execution.replay_policy import BucketDemand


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


def test_reward_capacity_evicts_stale_exact_demand_before_recent_fallback(monkeypatch):
    import torch
    from types import SimpleNamespace
    from experiments.backbone_graph import RewardGraphs
    cache = RewardGraphs(torch.nn.Linear(1,1), 2, cache_gib=1, cache_policy='bucket')
    cache.graphs.update(large=object(), small=object())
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


def test_selected_eviction_waits_until_step_boundary(monkeypatch):
    import torch
    from experiments.region_graph import SelectedGraphs
    cache = SelectedGraphs(None, 1, 1024, bucket_policy=True)
    old = object()
    cache.graphs['old'] = old
    cache.pending_victim = 'old'
    assert cache.graphs['old'] is old
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    cache.step_boundary()
    assert not cache.graphs and cache.bucket_evictions == 1
