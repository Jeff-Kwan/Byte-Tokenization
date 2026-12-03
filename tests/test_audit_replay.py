import inspect
import pytest
import torch
from execution.regions import ForwardEntry


class Pool:
    def __init__(self, identity): self.identity = identity
    def pool(self): return (self.identity, 0)



@pytest.mark.parametrize('policy',['legacy','retained','coverage'])
def test_archived_policies_are_rejected_without_silent_migration(policy):
    from experiments.backbone_graph import RewardGraphs,AttentionBackboneGraphs
    model=torch.nn.Linear(1,1)
    with pytest.raises(ValueError,match='archived'):
        RewardGraphs(model,2,cache_policy=policy)
    with pytest.raises(ValueError,match='archived'):
        AttentionBackboneGraphs(model,2,reward_cache_policy=policy)


def test_adaptive_defaults_without_starting_training(monkeypatch):
    import argparse
    from experiments import experiment
    from experiments.backbone_graph import RewardGraphs,AttentionBackboneGraphs
    assert inspect.signature(RewardGraphs).parameters['cache_policy'].default=='bucket'
    assert inspect.signature(AttentionBackboneGraphs).parameters['reward_cache_policy'].default=='bucket'
    parse=argparse.ArgumentParser.parse_args
    class Parsed(Exception):pass
    def capture(parser,*args,**kwargs):
        c=parse(parser,['train','--output','not-created'])
        assert c.reward_cache_policy=='bucket'
        raise Parsed()
    monkeypatch.setattr(argparse.ArgumentParser,'parse_args',capture)
    with pytest.raises(Parsed):experiment.main()


def test_cache_budget_deduplicates_shared_input_storage():
    from execution.accounting import cache_footprint
    x=torch.zeros(16);a=torch.zeros(4)
    entries={'a':ForwardEntry(Pool(1),(x,a),None),'b':ForwardEntry(Pool(2),(x[:8],),None)}
    r=cache_footprint({'a':100,'b':200},entries)
    assert r==dict(private_pool_bytes=300,static_input_bytes=80,total_bytes=380)


@pytest.mark.slow
@pytest.mark.cpu
def test_cache_estimate_never_denies_hardware_execution(monkeypatch):
    from experiments.backbone_graph import RewardGraphs
    cache=RewardGraphs(torch.nn.Linear(1,1),1,cache_gib=.000001)
    cache.graphs['old']=ForwardEntry(Pool(1),(torch.zeros(1),),None);cache.pool_bytes['old']=2000;cache.pool_shapes['old']=(1,128)
    def forbidden(*args,**kwargs):raise AssertionError('no hardware fraction guard')
    monkeypatch.setattr(torch.cuda,'get_device_properties',forbidden)
    def evict(k):
        for mapping in (cache.graphs,cache.pool_bytes,cache.pool_shapes):del mapping[k]
    monkeypatch.setattr(cache,'_evict',evict)
    assert cache._reserve_for(64,16384,'new')
    assert not cache.graphs






@pytest.mark.compile
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA')
def test_policy_layout_replaces_modes_and_preserves_rng_and_gradients():
    from experiments.policy_graph import PolicyLayoutGraphs
    from model.attention_hierarchy import AttentionHierarchy
    model=AttentionHierarchy((1,1),dim=8,heads=1).cuda()
    cache=PolicyLayoutGraphs(model,2);cache.demand.cooldown=0
    native=PolicyLayoutGraphs(model,0)
    available=torch.ones(2,1,16,device='cuda',dtype=torch.bool).expand(2,3,16)
    known=torch.rand(2,3,16,device='cuda')<.3
    for mode in ('known','sampled','threshold','known'):
        for _ in range(5):
            x=torch.randn(2,1,16,device='cuda',requires_grad=True)
            mask=known if mode=='known' else None;threshold=.5 if mode=='threshold' else None
            torch.cuda.manual_seed(55);a=cache(x,available,mask,threshold);after=torch.cuda.get_rng_state()
            torch.cuda.manual_seed(55);b=native(x,available,mask,threshold)
            assert torch.equal(after,torch.cuda.get_rng_state())
            for i,j in zip(a[1:],b[1:]):
                assert (j is None) if i is None else torch.equal(i,j)
            assert torch.equal(a[0][1],b[0][1])
            a[0][0].sum().backward();torch.testing.assert_close(x.grad,torch.full_like(x,3.))
            del a,b,x;cache.step_boundary();assert len(cache.graphs)<=2
    assert cache.retirement.evictions>=1 and cache.hits>0
    cache.clear()
