"""Actual-gradient optimizer controls for the two-scale replay adapter."""
import argparse,copy,json
from pathlib import Path
import pytest
import torch
from experiments.experiment import models,make_optimizer
from experiments.hierarchy_readiness import runtime

pytestmark=[pytest.mark.compile,pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA replay')]


def module_group(name):
    if name.startswith('gates.'):return 'gate'
    if name.startswith(('pooling.','pool_norms.')):return 'pooling'
    if name.startswith('stages.0.'):return 'fine_encoder'
    if name.startswith('stages.'):return 'coarse_backbone'
    if name.startswith(('merge.',)):return 'fusion'
    if name.startswith(('post.',)):return 'decoder'
    return 'embedding_readout'


def grouped_error(named_pairs):
    values={}
    for name,x,y in named_pairs:
        if x is None:continue
        group=module_group(name);values.setdefault(group,([],[]))
        values[group][0].append(x.detach().flatten());values[group][1].append(y.detach().flatten())
    result={}
    for group,(xs,ys) in values.items():
        x,y=torch.cat(xs).float(),torch.cat(ys).float()
        result[group]=dict(relative_l2=float((x-y).norm()/x.norm().clamp_min(1e-12)),max_absolute=float((x-y).abs().max()),
            cosine=float(torch.nn.functional.cosine_similarity(x,y,dim=0)) if x.norm()>0 and y.norm()>0 else None)
    return result


def test_actual_optimizer_updates_across_replacement():
    config_name='pg19-hierarchy-256d'
    torch.set_num_threads(1);torch.manual_seed(741)
    c=argparse.Namespace(**json.loads(Path('configs',config_name+'.json').read_text()))
    c.compile=False;c.fused_regions=True;c.coarse_graph_cache=1;c.reward_graph_cache=1;c.coarse_bucket_size=64
    native=next(iter(models(c,torch.device('cuda')).values()))
    for gate in native.gates:torch.nn.init.normal_(gate.weight,std=.05)
    fast=copy.deepcopy(native)
    graph=runtime(fast,c)
    for level in graph.levels:
        level.demand.cooldown=0;level.preparation_demand.cooldown=0
    demands=(graph.selected.demand,graph.reward.demand)
    for demand in demands:demand.cooldown=0
    lr=.0001;opts=[make_optimizer(m,lr,c.gate_lr_multiplier,weight_decay=.1) for m in (native,fast)]
    try:
        for length,rate,reclaim in [(128,.3,True),(192,.6,True),(128,.3,False),(128,0.,False),(128,.3,True)]:
            tokens=torch.randint(256,(2,length),device='cuda')
            a=torch.rand(2,3,length,device='cuda')<rate;a[:,2]=a[:,1]
            actions=(a,)
            # Identical pre-update weights and moments, without replacing gradients.
            fast.load_state_dict(native.state_dict());opts[1].load_state_dict(copy.deepcopy(opts[0].state_dict()))
            for _ in range(8):
                opts[1].zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):r=fast(tokens,3,actions=actions,stage_backbone=graph)
                r['loss'].backward();del r;graph.step_boundary()
            costs=[]
            for m,opt,backend in zip((native,fast),opts,(None,graph)):
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):r=m(tokens,3,actions=actions,stage_backbone=backend)
                costs.append(r['byte_costs'].detach().clone());r['loss'].backward();del r
            torch.testing.assert_close(*costs,atol=.03,rtol=.02)
            ga=[];gb=[]
            for (name,p),q in zip(native.named_parameters(),fast.parameters()):
                assert (p.grad is None)==(q.grad is None),name
                if p.grad is not None:ga.append(p.grad.flatten());gb.append(q.grad.flatten())
            x,y=torch.cat(ga),torch.cat(gb)
            assert (x-y).norm()<.04*x.norm().clamp_min(1e-12)
            diagnostics=dict(config=config_name,length=length,rate=rate,reclaim=reclaim,
                gradients=grouped_error((name,p.grad,q.grad) for (name,p),q in zip(native.named_parameters(),fast.parameters())))
            # Backbone magnitude must not hide a small gate/pooling error.
            for group, error in diagnostics['gradients'].items():
                assert error['relative_l2'] < .04 or error['max_absolute'] < 2e-5, (group,error)
            before=[p.detach().clone() for p in native.parameters()]
            for opt in opts:opt.step()  # Each uses its OWN computed gradients.
            diagnostics['updates']=grouped_error((name,p.detach()-old,q.detach()-old) for (name,p),q,old in zip(native.named_parameters(),fast.parameters(),before))
            for p,q in zip(native.parameters(),fast.parameters()):
                # Existing BF16 actual-update bound (2.1*LR), not bitwise gradients.
                assert float((p.detach()-q.detach()).abs().max())<2.1*lr
                assert (p in opts[0].state)==(q in opts[1].state)
            for field in ('exp_avg','exp_avg_sq'):
                x=torch.cat([opts[0].state[p][field].flatten() for p in native.parameters() if p in opts[0].state])
                y=torch.cat([opts[1].state[p][field].flatten() for p in fast.parameters() if p in opts[1].state])
                assert (x-y).norm()<.04*x.norm().clamp_min(1e-12)
                diagnostics[field]=grouped_error((name,opts[0].state[p][field],opts[1].state[q][field])
                    for (name,p),q in zip(native.named_parameters(),fast.parameters()) if p in opts[0].state)
                for group, error in diagnostics[field].items():
                    floor=2e-6 if field=='exp_avg' else 2e-8
                    assert error['relative_l2'] < .04 or error['max_absolute'] < floor, (field,group,error)
            for p,q in zip(native.parameters(),fast.parameters()):
                if p in opts[0].state:assert torch.equal(opts[0].state[p]['step'],opts[1].state[q]['step'])
            del costs;graph.step_boundary()
            print('EQUIVALENCE '+json.dumps(diagnostics),flush=True)
            if reclaim:
                for opt in opts:opt.zero_grad(set_to_none=True)
                manager=graph.residency;manager._refresh()
                available=manager._available(exact=True)
                # Exceed incidental allocator/GC fluctuations, not just one byte.
                manager.ensure(available+2**30,required=False)
        assert graph.residency.reclaims>0
        assert graph.selected.hits>0 and graph.selected.bucket_evictions>0
    finally:graph.clear()
