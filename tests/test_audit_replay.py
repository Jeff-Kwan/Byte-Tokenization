import inspect
import pytest
import torch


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
    entries={'a':(None,(x,a)),'b':(None,(x[:8],))}
    r=cache_footprint({'a':100,'b':200},entries)
    assert r==dict(private_pool_bytes=300,static_input_bytes=80,total_bytes=380)


def test_cache_estimate_never_denies_hardware_execution(monkeypatch):
    from experiments.backbone_graph import RewardGraphs
    cache=RewardGraphs(torch.nn.Linear(1,1),1,cache_gib=.000001)
    cache.graphs['old']=(None,(torch.zeros(1),));cache.pool_bytes['old']=2000;cache.pool_shapes['old']=(1,128)
    def forbidden(*args,**kwargs):raise AssertionError('no hardware fraction guard')
    monkeypatch.setattr(torch.cuda,'get_device_properties',forbidden)
    def evict(k):
        for mapping in (cache.graphs,cache.pool_bytes,cache.pool_shapes):del mapping[k]
    monkeypatch.setattr(cache,'_evict',evict)
    assert cache._reserve_for(64,16384,'new')
    assert not cache.graphs


@pytest.mark.compile
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA')
def test_result_cache_replaces_more_than_two_semantic_variants():
    from model.multiscale_attention import MultiscaleAttentionHierarchy
    from experiments.region_graph import ResultGraphs
    torch.manual_seed(83);torch.set_num_threads(1)
    model=MultiscaleAttentionHierarchy((1,1,1),dim=8,heads=1,lambda_emit=.1,count_standardized_advantage=False,lambda_count_advantage=0.,efficiency_normalization="mean").cuda()
    cache=ResultGraphs(model,2);cache.demand.cooldown=0;native=ResultGraphs(model,0)
    for shared,empty,skip in [(True,False,False),(False,False,False),(True,True,False),(False,False,True),(True,False,False)]:
        for _ in range(5):
            selected=torch.rand(2,1,8,device='cuda',requires_grad=True);ref=selected.detach().clone().requires_grad_()
            z=torch.randn(2,1 if shared else 3,8,device='cuda',requires_grad=True);zz=z.detach().clone().requires_grad_()
            mid=torch.randn(2,3,8,device='cuda',requires_grad=not empty);mm=mid.detach().clone().requires_grad_(not empty)
            actions=torch.rand(2,3,8,device='cuda')<.3
            eligible=torch.ones(2,1,8,device='cuda',dtype=torch.bool).expand(2,3,8)
            em=torch.zeros_like(eligible) if empty else torch.ones_like(eligible)
            costs=torch.rand(2,3,8,device='cuda')
            if skip:costs=costs[:,:1].expand_as(costs)
            p=[(z.expand(2,3,8),actions,eligible),(mid,actions&em,em)]
            q=[(zz.expand(2,3,8),actions,eligible),(mm,actions&em,em)]
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                got=cache(torch.zeros(1,device='cuda'),selected,costs,p,skip)
                want=native(torch.zeros(1,device='cuda'),ref,costs,q,skip)
            torch.testing.assert_close(got['loss'],want['loss'],atol=2e-6,rtol=2e-5)
            got['loss'].backward();want['loss'].backward()
            for a,b in [(selected,ref),(z,zz),(mid,mm)]:
                assert (a.grad is None)==(b.grad is None)
                if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=2e-6,rtol=2e-5)
            del got,want,p,q,selected,ref,z,zz,mid,mm
            cache.step_boundary();assert len(cache.graphs)<=2
    assert cache.retirement.evictions>=3 and cache.hits>0
    cache.clear()


@pytest.mark.compile
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA')
def test_measured_budget_declines_retention_not_execution_and_can_recover():
    from experiments.backbone_graph import RewardGraphs
    from experiments.multiscale_graph import NestedDecoderGraphs
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__();self.w=torch.nn.Parameter(torch.ones(()));self.stages=torch.nn.ModuleList([torch.nn.Identity()]*3)
            self.post=None;self.middle_post=torch.nn.Identity();self.scale_widths=(8,8,8)
        @staticmethod
        def coarse_slots(n,length,grid):return (n+grid-1)//grid*grid
        def _packed_route_objective(self,tokens,fine,rows,masks,*args,**kwargs):
            value=masks[:,None].float()*self.w
            return value,value
        def decode_nested(self,tokens,fine,middle,first,second,top_slots,ablate):
            costs=fine.square().mean(-1)*self.w;return costs,costs
    model=Toy().cuda();tokens=torch.zeros(1,128,device='cuda',dtype=torch.long)
    fine=torch.randn(1,1,128,8,device='cuda');mask=torch.ones(1,128,device='cuda',dtype=torch.bool);rows=torch.zeros(1,device='cuda',dtype=torch.long)
    one=RewardGraphs(model,1,cache_gib=.000001,admission_hits=1)
    nested=NestedDecoderGraphs(model,selected_max=0,reward_max=1,reward_gib=.000001,bucket=32)
    mid=torch.randn(1,1,32,8,device='cuda');second=torch.ones(1,1,32,device='cuda',dtype=torch.bool)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        a=one(tokens,fine,rows,mask,False,emission_count=128)
        torch.testing.assert_close(a,mask[:,None].float())
        for _ in range(4):b=nested(tokens,fine,mid,mask[:,None],second,32)[1]
        torch.testing.assert_close(b,fine.square().mean(-1))
        assert not one.graphs and not nested.graphs[False]
        assert one.admission_rejections==1 and nested.rejections==1
        one.byte_budget=2**30;nested.reward_budget=2**30
        for _ in range(66):
            a=one(tokens,fine,rows,mask,False,emission_count=128)
            b=nested(tokens,fine,mid,mask[:,None],second,32)[1]
        assert one.graphs and nested.graphs[False]
    nested.clear()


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
            for i,j in zip(a[1:],b[1:]):assert torch.equal(i,j)
            assert torch.equal(a[0][1],b[0][1])
            a[0][0].sum().backward();torch.testing.assert_close(x.grad,torch.full_like(x,3.))
            del a,b,x;cache.step_boundary();assert len(cache.graphs)<=2
    assert cache.retirement.evictions>=1 and cache.hits>0
    cache.clear()
