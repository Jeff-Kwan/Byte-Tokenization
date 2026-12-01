"""Actual-gradient optimizer controls for the multilevel replay adapter."""
import argparse,copy,json
from pathlib import Path
import pytest
import torch
from experiments.experiment import models,make_optimizer
from experiments.hierarchy_readiness import runtime

pytestmark=[pytest.mark.compile,pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA replay')]


def test_multilevel_actual_optimizer_updates_across_replacement():
    torch.set_num_threads(1);torch.manual_seed(741)
    c=argparse.Namespace(**json.loads(Path('configs/pg19-multiscale-global-rope-global-rope.json').read_text()))
    c.compile=False;c.fused_regions=True;c.coarse_graph_cache=1;c.reward_graph_cache=1;c.coarse_bucket_size=64
    native=next(iter(models(c,torch.device('cuda')).values()))
    for gate in native.gates:torch.nn.init.normal_(gate.weight,std=.05)
    fast=copy.deepcopy(native)
    graph=runtime(fast,c)
    for level in graph.levels:
        level.demand.cooldown=0;level.preparation_demand.cooldown=0
    for demand in graph.nested.demand.values():demand.cooldown=0
    lr=.0001;opts=[make_optimizer(m,lr,c.gate_lr_multiplier,weight_decay=.1) for m in (native,fast)]
    try:
        for length,rate,top in [(128,.3,.4),(192,.6,.4),(128,.3,0.),(128,0.,0.),(128,.3,.4)]:
            tokens=torch.randint(256,(2,length),device='cuda')
            a=torch.rand(2,3,length,device='cuda')<rate;a[:,2]=a[:,1]
            b=(torch.rand_like(a,dtype=torch.float32)<top)&a
            # Identical pre-update weights and moments, without replacing gradients.
            fast.load_state_dict(native.state_dict());opts[1].load_state_dict(copy.deepcopy(opts[0].state_dict()))
            for _ in range(8):
                opts[1].zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):r=fast(tokens,3,actions=(a,b),stage_backbone=graph)
                r['loss'].backward();del r;graph.step_boundary()
            costs=[]
            for m,opt,backend in zip((native,fast),opts,(None,graph)):
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):r=m(tokens,3,actions=(a,b),stage_backbone=backend)
                costs.append(r['byte_costs'].detach().clone());r['loss'].backward();del r
            torch.testing.assert_close(*costs,atol=.03,rtol=.02)
            ga=[];gb=[]
            for (name,p),q in zip(native.named_parameters(),fast.parameters()):
                assert (p.grad is None)==(q.grad is None),name
                if p.grad is not None:ga.append(p.grad.flatten());gb.append(q.grad.flatten())
            x,y=torch.cat(ga),torch.cat(gb)
            assert (x-y).norm()<.04*x.norm().clamp_min(1e-12)
            for opt in opts:opt.step()  # Each uses its OWN computed gradients.
            for p,q in zip(native.parameters(),fast.parameters()):
                # Existing BF16 actual-update bound (2.1*LR), not bitwise gradients.
                assert float((p.detach()-q.detach()).abs().max())<2.1*lr
                assert (p in opts[0].state)==(q in opts[1].state)
            for field in ('exp_avg','exp_avg_sq'):
                x=torch.cat([opts[0].state[p][field].flatten() for p in native.parameters() if p in opts[0].state])
                y=torch.cat([opts[1].state[p][field].flatten() for p in fast.parameters() if p in opts[1].state])
                assert (x-y).norm()<.04*x.norm().clamp_min(1e-12)
            for p,q in zip(native.parameters(),fast.parameters()):
                if p in opts[0].state:assert torch.equal(opts[0].state[p]['step'],opts[1].state[q]['step'])
            del costs;graph.step_boundary()
        assert graph.levels[1].hits>0 and graph.levels[1].retirement.evictions>0
    finally:graph.clear()
