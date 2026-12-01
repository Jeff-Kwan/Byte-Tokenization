"""Repeated real CUDA capture/retirement with bounded live graph residency."""
import copy
import pytest
import torch
from torch import nn

pytestmark=[pytest.mark.compile,pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA graphs')]


def test_repeated_eviction_optimizer_stress():
    from experiments.region_graph import SelectedGraphs
    torch.set_num_threads(1);torch.manual_seed(322)
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__();self.proj=nn.Linear(8,8);self.stages=nn.ModuleList([nn.Identity(),nn.Identity()]);self.post=None
        @staticmethod
        def coarse_slots(n,length,grid):return (n+grid-1)//grid*grid
        def _packed_route_objective(self,tokens,fine,rows,masks,run,ablate,slots,**kw):
            z=self.proj(fine[:,:,:slots]);return z,z.square().mean(-1)
    model=Tiny().cuda();native=copy.deepcopy(model)
    opts=[torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.1) for m in (model,native)]
    cache=SelectedGraphs(model,1,16)
    tokens=torch.zeros(2,128,device='cuda',dtype=torch.long);rows=torch.arange(2,device='cuda')
    for size in (16,64,32,96,16,96,32,64):
        for step in range(66):
            x=torch.randn(2,1,128,8,device='cuda',requires_grad=True);y=x.detach().clone().requires_grad_()
            mask=(torch.arange(128,device='cuda')[None]<size).expand(2,-1)
            for opt in opts:opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                actual=cache(tokens,x,rows,mask,False,emission_count=size,identity_rows=True)[1]
                capacity=max([size]+[key[1] for key in cache.graphs])
                expected=native._packed_route_objective(tokens,y,rows,mask,None,False,slots=capacity)[1]
            torch.testing.assert_close(actual,expected,atol=.002,rtol=.02)
            actual.mean().backward();expected.mean().backward()
            torch.testing.assert_close(x.grad,y.grad,atol=.0002,rtol=.03)
            for p,q in zip(model.parameters(),native.parameters()):torch.testing.assert_close(p.grad,q.grad,atol=.0002,rtol=.03)
            for opt in opts:opt.step()
            for p,q in zip(model.parameters(),native.parameters()):
                torch.testing.assert_close(p,q,atol=.00002,rtol=.002)
                for key in ('exp_avg','exp_avg_sq'):torch.testing.assert_close(opts[0].state[p][key],opts[1].state[q][key],atol=.0002,rtol=.03)
            del actual,expected,x,y
            cache.step_boundary();assert len(cache.graphs)<=1
    assert cache.captures>=8 and cache.bucket_evictions>=7
    assert cache.boundary_eviction.blocked==0
    torch.cuda.synchronize();cache.graphs.clear()


def test_generic_stage_bucket_replacement():
    from experiments.backbone_graph import AttentionBackboneGraphs
    torch.manual_seed(55)
    class Model(nn.Module):
        def __init__(self):super().__init__();self.stages=nn.ModuleList([nn.Identity(),nn.Linear(8,8)])
    model=Model().cuda();native=copy.deepcopy(model)
    cache=AttentionBackboneGraphs(model,1,reward_cache_policy='bucket',coarse_bucket_size=32)
    opts=[torch.optim.AdamW(m.parameters(),lr=.001) for m in (model,native)]
    for size in (16,64,32,96):
        for _ in range(5):
            x=torch.randn(2,size,8,device='cuda',requires_grad=True);y=x.detach().clone().requires_grad_()
            for opt in opts:opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                actual=cache(1,x);expected=native.stages[1](y)
            torch.testing.assert_close(actual,expected,atol=.002,rtol=.02)
            actual.square().mean().backward();expected.square().mean().backward()
            torch.testing.assert_close(x.grad,y.grad,atol=.0002,rtol=.03)
            for opt in opts:opt.step()
            del actual,expected,x,y
            cache.step_boundary();cache.stage_bucket_demands[1].cooldown=0
            assert len(cache._graphs[1])<=1
    assert cache.stage_bucket_evictions[1].evictions>=2
    cache.clear()


def test_nested_selected_decoder_boundary_replacement():
    from experiments.multiscale_graph import NestedDecoderGraphs
    torch.manual_seed(48)
    class Decoder(nn.Module):
        def __init__(self):
            super().__init__();self.proj=nn.Linear(8,8);self.stages=nn.ModuleList([nn.Identity(),nn.Identity(),nn.Linear(8,8)])
            self.middle_post=nn.Identity();self.post=None;self.scale_widths=(8,8,8)
        @staticmethod
        def coarse_slots(n,length,grid):return (n+grid-1)//grid*grid
        def decode_nested(self,tokens,fine,middle,first,second,top_slots,ablate):
            z=self.proj(fine)+middle.mean(2,keepdim=True)
            if top_slots:z=z+self.stages[2](middle[:,:,:top_slots]).mean(2,keepdim=True)
            return z,z.square().mean(-1)
    model=Decoder().cuda();native=copy.deepcopy(model)
    cache=NestedDecoderGraphs(model,selected_max=1,reward_max=0,bucket=32)
    cache.demand[True].cooldown=0
    opts=[torch.optim.AdamW(m.parameters(),lr=.001) for m in (model,native)]
    tokens=torch.zeros(1,128,device='cuda',dtype=torch.long);first=torch.zeros(1,1,128,device='cuda',dtype=torch.bool)
    for n,top in [(16,8)]*5+[(48,32)]*5+[(16,0)]*5+[(16,8)]*5:
        h=torch.randn(1,1,128,8,device='cuda',requires_grad=True);mid=torch.randn(1,1,n,8,device='cuda',requires_grad=True)
        x=h.detach().clone().requires_grad_();y=mid.detach().clone().requires_grad_()
        second=torch.zeros(1,1,n,device='cuda',dtype=torch.bool)
        for opt in opts:opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            actual=cache(tokens,h,mid,first,second,top)[1]
            c1=model.coarse_slots(n,128,32);c2=model.coarse_slots(top,n,32)
            for key in cache.graphs[True]:
                if key[1]>=c1 and key[2]>=c2 and (key[2]==0)==(c2==0):c1,c2=key[1:]
            expected=native.decode_nested(tokens,x,torch.nn.functional.pad(y,(0,0,0,c1-n)),first,second,c2,False)[1]
        torch.testing.assert_close(actual,expected,atol=.002,rtol=.02)
        actual.mean().backward();expected.mean().backward()
        for p,q in zip(model.parameters(),native.parameters()):
            assert (p.grad is None)==(q.grad is None)
            if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=.0002,rtol=.03)
        for opt in opts:opt.step()
        for p,q in zip(model.parameters(),native.parameters()):
            torch.testing.assert_close(p,q,atol=.00003,rtol=.003)
            for field in ('exp_avg','exp_avg_sq'):
                if field in opts[0].state[p]:torch.testing.assert_close(opts[0].state[p][field],opts[1].state[q][field],atol=.0002,rtol=.03)
        del actual,expected,h,mid,x,y
        cache.step_boundary();assert len(cache.graphs[True])<=1
    assert cache.selected_retirement.evictions>=2
    cache.clear()


def test_gpu_live_autograd_context_defers_eviction():
    from experiments.region_graph import SelectedGraphs
    torch.manual_seed(38)
    from model.attention_hierarchy import AttentionHierarchy
    model=AttentionHierarchy((1,1),dim=32,heads=1,window=32,post_depth=1).cuda()
    cache=SelectedGraphs(model,1,32);cache.demand.cooldown=0
    tokens=torch.randint(256,(2,128),device='cuda');rows=torch.arange(2,device='cuda')
    fine=torch.randn(2,1,128,32,device='cuda',requires_grad=True)
    def run(n):
        mask=(torch.arange(128,device='cuda')[None]<n).expand(2,-1)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            return cache(tokens,fine,rows,mask,False,model.pooling[0].prepare(fine),emission_count=n,identity_rows=True)[1]
    for _ in range(4):
        costs=run(64);costs.mean().backward();del costs
        model.zero_grad(set_to_none=True);fine.grad=None;cache.step_boundary()
    held=run(64)
    # Native96 preparation replaces the module's64-token mask while the old
    # autograd graph is held. Its OwnedReplay must keep the original mask alive.
    for _ in range(4):discard=run(96);del discard
    cache.step_boundary()
    assert cache.bucket_evictions==0 and cache.boundary_eviction.blocked==1
    held.mean().backward();del held
    cache.step_boundary();assert cache.bucket_evictions==1
    costs=run(96);costs.mean().backward();del costs
    torch.cuda.synchronize();cache.graphs.clear()
