"""Retained no-grad replay costs and downstream gate/AdamW behavior."""
import copy
import os
import pytest
import torch
from model.attention_hierarchy import AttentionHierarchy
from experiments.backbone_graph import RewardGraphs


@pytest.fixture
def deterministic_cuda():
    previous=torch.are_deterministic_algorithms_enabled()
    tf32=torch.backends.cuda.matmul.allow_tf32
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    yield
    torch.use_deterministic_algorithms(previous)
    torch.backends.cuda.matmul.allow_tf32=tf32


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA replay')
def test_retained_replay_padding_weight_updates_and_adamw():
    torch.manual_seed(71)
    model=AttentionHierarchy((1,1),dim=64,heads=2,window=32,post_depth=1).cuda()
    reference=copy.deepcopy(model)
    cache=RewardGraphs(model,2,coarse_bucket_size=32,bucket_rows=True,admission_hits=1,cache_policy="retained")
    eager=RewardGraphs(reference,0,coarse_bucket_size=32,bucket_rows=True)
    tokens=torch.randint(256,(2,128),device='cuda')
    fine=torch.randn(2,1,128,64,device='cuda')
    opts=[torch.optim.AdamW(m.parameters(),lr=.001) for m in (model,reference)]
    for count in (4,3,2):
        rows=torch.arange(count,device='cuda')%2
        masks=torch.rand(count,128,device='cuda')<(.35 if count==4 else .08)
        # Reference uses the same four-row capacity, excluding batch-size rounding.
        pad=4-count
        rr=torch.nn.functional.pad(rows,(0,pad))
        mm=torch.nn.functional.pad(masks,(0,0,0,pad))
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            a=cache(tokens,fine,rows,masks,False,max_rows=4,emission_count=int(masks.sum(-1).max())).clone()
            b=eager(tokens,fine,rr,mm,False,max_rows=4,emission_count=max(shape[1] for shape in cache.pool_shapes.values()))[:count].clone()
        torch.testing.assert_close(a,b,atol=0,rtol=0)
        # Rewards train policy only; use identical features/actions to expose
        # differences through the actual routing loss and AdamW states.
        costs=a[:,0].unflatten(0,(1,count));refcosts=b[:,0].unflatten(0,(1,count))
        from model.routed import routing_loss
        features=torch.randn(1,count,128,64,device='cuda')
        for m,opt,c in zip((model,reference),opts,(costs,refcosts)):
            opt.zero_grad(set_to_none=True)
            logits=m.gates[0](features).squeeze(-1)
            routing_loss(c,logits,masks[None],count_standardized_advantage=True,efficiency_temperature=4,efficiency_normalization='sign-mass').backward()
        for p,q in zip(model.parameters(),reference.parameters()):
            assert (p.grad is None)==(q.grad is None)
            if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=0,rtol=0)
        for opt in opts:opt.step()
        for p,q in zip(model.parameters(),reference.parameters()):
            torch.testing.assert_close(p,q,atol=0,rtol=0)
            for name in ('exp_avg','exp_avg_sq'):
                if name in opts[0].state[p]:torch.testing.assert_close(opts[0].state[p][name],opts[1].state[q][name],atol=0,rtol=0)
        # Captured weights must reflect changes outside the policy too.
        with torch.no_grad():
            for m in (model,reference):m.readout.weight[0].add_(.001)
    assert cache.captures==1 and cache.compatible_hits>=2 and cache.evictions==0
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA replay')
@pytest.mark.parametrize("cache_policy", ["retained", "coverage", "bucket"])
def test_full_training_gradients_and_adamw_match_legacy_rewards(deterministic_cuda,cache_policy):
    from experiments.backbone_graph import RewardGraphs
    torch.manual_seed(72)
    length=int(os.environ.get('REWARD_TEST_LENGTH','128'))
    batch=int(os.environ.get('REWARD_TEST_BATCH','2'))
    reference=AttentionHierarchy((1,3),dim=64,heads=2,window=128 if length>128 else 32,post_depth=2).cuda()
    fast=copy.deepcopy(reference)
    class Runtime:
        coarse_bucket_size=128
        def __init__(self,m,policy):
            self.model=m
            self.reward=RewardGraphs(m,4,128,True,admission_hits=1,cache_policy=policy)
        def __call__(self,i,x):return self.model.stages[i](x)
    runtimes=[Runtime(reference,'legacy'),Runtime(fast,cache_policy)]
    for m in (reference,fast):m.single_route_ntp=True;m.deduplicate_routes=True
    opts=[torch.optim.AdamW(m.parameters(),lr=.001) for m in (reference,fast)]
    for _ in range(3):
        tokens=torch.randint(256,(batch,length),device='cuda')
        masks=torch.rand(batch,5,length,device='cuda')<.4
        outputs=[]
        for m,opt,rt in zip((reference,fast),opts,runtimes):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                r=m(tokens,5,actions=(masks,),stage_backbone=rt)
            outputs.append(r['byte_costs'].detach().clone())
            r['loss'].backward()
        torch.testing.assert_close(*outputs,atol=0,rtol=0)
        for p,q in zip(reference.parameters(),fast.parameters()):
            assert (p.grad is None)==(q.grad is None)
            if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=0,rtol=0)
        for opt in opts:opt.step()
        for p,q in zip(reference.parameters(),fast.parameters()):
            torch.testing.assert_close(p,q,atol=0,rtol=0)
            for name in ('exp_avg','exp_avg_sq'):
                if name in opts[0].state[p]:torch.testing.assert_close(opts[0].state[p][name],opts[1].state[q][name],atol=0,rtol=0)
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA replay')
def test_policy_shifts_throttle_capture_without_lifetime_limit():
    class Predictor(torch.nn.Module):
        post=None
        def __init__(self):
            super().__init__();self.scale=torch.nn.Parameter(torch.ones((),device='cuda'))
            self.stages=torch.nn.ModuleList([torch.nn.Identity(),torch.nn.Identity()])
        @staticmethod
        def coarse_slots(n,length,grid):return n
        def _packed_route_objective(self,tokens,fine,rows,masks,run,ablate,slots=None,prepared=None):
            return None,(masks.float()*self.scale)[:,None]
    m=Predictor();cache=RewardGraphs(m,1,admission_hits=1)
    tokens=torch.zeros(1,128,dtype=torch.long,device='cuda')
    fine=torch.zeros(1,1,128,64,device='cuda');rows=torch.zeros(1,dtype=torch.long,device='cuda')
    for n in (16,32,64,16,32,64,16):
        cache.recent.clear()  # Simulate an old mode aging out of recent history.
        cache.calls+=64  # Each regime persists beyond the rate cooldown.
        mask=torch.arange(128,device='cuda')[None]<n
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            actual=cache(tokens,fine,rows,mask,False,emission_count=n).clone()
        torch.testing.assert_close(actual[:,0],mask.float())
    assert cache.captures>2  # Adaptation must continue past the former lifetime cap.
    captures=cache.captures
    cache.last_capture_call=cache.calls
    cache._release_for_fallback()
    # Immediate recapture is throttled, but the same shape can return later.
    with torch.autocast('cuda',dtype=torch.bfloat16):cache(tokens,fine,rows,mask,False,emission_count=16)
    assert cache.captures==captures
    cache.calls+=64
    with torch.autocast('cuda',dtype=torch.bfloat16):cache(tokens,fine,rows,mask,False,emission_count=16)
    assert cache.captures==captures+1


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA replay')
@pytest.mark.parametrize("bucket", [False, True])
def test_selected_capacity_gradients_and_optimizer(deterministic_cuda,bucket):
    from experiments.region_graph import SelectedGraphs
    torch.manual_seed(74)
    reference=AttentionHierarchy((1,2),dim=64,heads=2,window=32,post_depth=1).cuda()
    model=copy.deepcopy(reference)
    cache=SelectedGraphs(model,2 if bucket else 1,32,bucket_policy=bucket)
    opts=[torch.optim.AdamW(m.parameters(),lr=.001) for m in (reference,model)]
    tokens=torch.randint(256,(2,128),device='cuda');rows=torch.arange(2,device='cuda')
    for count in (60,16,40):
        if bucket:cache.demand.clock += 64
        features=torch.randn(2,1,128,64,device='cuda')
        masks=(torch.arange(128,device='cuda')[None]<count).expand(2,-1)
        for _ in range(4):
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                fine=features.clone().requires_grad_();prepared=model.pooling[0].prepare(fine)
                costs=cache(tokens,fine,rows,masks,False,prepared,emission_count=count,identity_rows=True)[1]
            costs.mean().backward();model.zero_grad(set_to_none=True)
        grads=[];cost_values=[]
        for m,opt in zip((reference,model),opts):
            opt.zero_grad(set_to_none=True)
            fine=features.clone().requires_grad_()
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                prepared=m.pooling[0].prepare(fine)
                if m is model:cost=cache(tokens,fine,rows,masks,False,prepared,emission_count=count,identity_rows=True)[1]
                else:cost=m._packed_route_objective(tokens,fine,rows,masks,lambda i,x:m.stages[i](x),False,slots=(model.coarse_slots(count,128,32) if bucket else 64),prepared=prepared,identity_rows=True)[1]
            cost.mean().backward();grads.append(fine.grad.clone());cost_values.append(cost.detach().clone())
        torch.testing.assert_close(*cost_values,atol=0,rtol=0,msg=f"count={count}, bucket={bucket}")
        torch.testing.assert_close(*grads,atol=2e-4,rtol=2e-3)
        for p,q in zip(reference.parameters(),model.parameters()):
            assert (p.grad is None)==(q.grad is None)
            if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=2e-4,rtol=2e-3)
        for opt in opts:opt.step()
        for p,q in zip(reference.parameters(),model.parameters()):
            torch.testing.assert_close(p,q,atol=2e-5,rtol=2e-4)
            for name in ('exp_avg','exp_avg_sq'):
                if name in opts[0].state[p]:torch.testing.assert_close(opts[0].state[p][name],opts[1].state[q][name],atol=2e-4,rtol=2e-3)
    assert len(cache.graphs)==(2 if bucket else 1)
    if not bucket:assert cache.compatible_hits>0
    torch.cuda.synchronize();cache.graphs.clear()


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA replay')
def test_training_retirement_after_backward_and_optimizer(deterministic_cuda):
    from experiments.region_graph import SelectedGraphs
    torch.manual_seed(91)
    model=AttentionHierarchy((1,1),dim=64,heads=2,window=32,post_depth=1).cuda()
    reference=copy.deepcopy(model)
    cache=SelectedGraphs(model,1,32,scheduling=True)
    opts=[torch.optim.AdamW(m.parameters(),lr=.001) for m in (model,reference)]
    tokens=torch.randint(256,(2,128),device='cuda');rows=torch.arange(2,device='cuda')
    for n in (16,48,16):
        features=torch.randn(2,1,128,64,device='cuda')
        masks=(torch.arange(128,device='cuda')[None]<n).expand(2,-1)
        # Four calls establish demand; backward must complete on every call.
        for _ in range(4):
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                fine=features.clone().requires_grad_()
                costs=cache(tokens,fine,rows,masks,False,model.pooling[0].prepare(fine),emission_count=n,identity_rows=True)[1]
            costs.mean().backward();model.zero_grad(set_to_none=True)
        for m,opt in zip((model,reference),opts):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                fine=features.clone().requires_grad_();prepared=m.pooling[0].prepare(fine)
                if m is model:
                    costs=cache(tokens,fine,rows,masks,False,prepared,emission_count=n,identity_rows=True)[1]
                else:
                    costs=m._packed_route_objective(tokens,fine,rows,masks,lambda i,x:m.stages[i](x),False,
                        slots=max([m.coarse_slots(n,128,32)]+[k[1] for k in cache.graphs]),prepared=prepared,identity_rows=True)[1]
            costs.mean().backward()
        for a,b in zip(model.parameters(),reference.parameters()):
            assert (a.grad is None)==(b.grad is None)
            if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=2e-4,rtol=2e-3)
        for opt in opts:opt.step()
        del costs,fine,prepared
        if n==16 and cache.retirement.evictions==0:
            # Force the retirement decision, isolating lifetime handling from
            # timing noise. Pending work cannot delete a graph during forward.
            cache.retirement.pending=list(cache.graphs)
            assert cache.graphs
        cache.step_boundary()
        for a,b in zip(model.parameters(),reference.parameters()):
            torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-4)
            for name in ('exp_avg','exp_avg_sq'):
                if name in opts[0].state[a]:torch.testing.assert_close(opts[0].state[a][name],opts[1].state[b][name],atol=2e-4,rtol=2e-3)
    assert cache.retirement.evictions==1
    assert cache.graphs


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA replay')
def test_bucket_reward_shrinks_and_recaptures_after_eviction():
    class Predictor(torch.nn.Module):
        post=None
        def __init__(self):
            super().__init__()
            self.scale=torch.nn.Parameter(torch.ones((),device='cuda'))
            self.stages=torch.nn.ModuleList([torch.nn.Identity(),torch.nn.Identity()])
        @staticmethod
        def coarse_slots(n,length,grid):return n
        def _packed_route_objective(self,tokens,fine,rows,masks,run,ablate,slots=None,prepared=None):
            return None,(masks.float()*self.scale)[:,None]
    model=Predictor()
    cache=RewardGraphs(model,1,cache_policy='bucket',admission_hits=2,cache_gib=1)
    tokens=torch.zeros(1,128,dtype=torch.long,device='cuda')
    fine=torch.zeros(1,1,128,64,device='cuda');rows=torch.zeros(1,dtype=torch.long,device='cuda')
    for n in (64,16,48,16):
        masks=torch.arange(128,device='cuda')[None]<n
        for _ in range(66):
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                actual=cache(tokens,fine,rows,masks,False,emission_count=n).clone()
            torch.testing.assert_close(actual[:,0],masks.float())
        assert list(cache.pool_shapes.values())==[(1,n)]
    assert cache.captures==4 and cache.evictions==3


@pytest.mark.compile
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA replay')
def test_selected_bucket_replaces_only_after_completed_step(deterministic_cuda):
    from experiments.region_graph import SelectedGraphs
    torch.manual_seed(119)
    model=AttentionHierarchy((1,1),dim=32,heads=1,window=32,post_depth=1).cuda()
    reference=copy.deepcopy(model)
    cache=SelectedGraphs(model,1,32,bucket_policy=True)
    cache.demand.cooldown=0  # Exercise repeated replacement without64-step holds.
    tokens=torch.randint(256,(2,128),device='cuda');rows=torch.arange(2,device='cuda')
    optimizers=[torch.optim.AdamW(m.parameters(),lr=.001) for m in (model,reference)]
    for n in [64]*4+[16]*5+[96]*5+[16]*5:
        features=torch.randn(2,1,128,32,device='cuda')
        masks=(torch.arange(128,device='cuda')[None]<n).expand(2,-1)
        gradients=[];losses=[]
        for owner in (model,reference):
            owner.zero_grad(set_to_none=True)
            fine=features.detach().clone().requires_grad_()
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                prepared=owner.pooling[0].prepare(fine)
                if owner is model:
                    costs=cache(tokens,fine,rows,masks,False,prepared,emission_count=n,identity_rows=True)[1]
                else:
                    costs=owner._packed_route_objective(tokens,fine,rows,masks,lambda i,x:owner.stages[i](x),False,
                        slots=max([model.coarse_slots(n,128,32)]+[k[1] for k in cache.graphs]),prepared=prepared,identity_rows=True)[1]
            costs.mean().backward()
            losses.append(costs.detach());gradients.append(fine.grad.detach().clone())
        torch.testing.assert_close(*losses,atol=.02,rtol=.01)
        torch.testing.assert_close(*gradients,atol=.0002,rtol=.03)
        for a,b in zip(model.parameters(),reference.parameters()):
            assert (a.grad is None)==(b.grad is None)
            if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=.0002,rtol=.03)
        for opt in optimizers:opt.step()
        for a,b in zip(model.parameters(),reference.parameters()):
            torch.testing.assert_close(a,b,atol=.00003,rtol=.003)
            for field in ('exp_avg','exp_avg_sq'):
                if field in optimizers[0].state[a]:torch.testing.assert_close(optimizers[0].state[a][field],optimizers[1].state[b][field],atol=.0002,rtol=.03)
        del costs,fine,prepared
        cache.step_boundary()
        assert len(cache.graphs)<=1
    assert cache.captures>=3 and cache.bucket_evictions>=2
    assert cache.compatible_hits>0 and cache.calls>cache.hits
    torch.cuda.synchronize();cache.graphs.clear()
