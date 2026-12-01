"""GPU controls for the three-scale fast objective and deterministic regions."""
import copy,json
import pytest
import torch
from experiments.experiment import models,make_optimizer
from experiments.hierarchy_readiness import runtime
from pathlib import Path
import argparse

pytestmark=[pytest.mark.compile,pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA replay')]


def test_prefix_metadata_transfer_can_overlap_projections():
    from types import SimpleNamespace
    from model.multiscale_attention import MultiscaleAttentionHierarchy
    holder=SimpleNamespace()
    metadata=torch.tensor([4,20,17],device='cuda')
    finish=MultiscaleAttentionHierarchy._begin_metadata_transfer(holder,metadata)
    # Work enqueued after the copy/event must not change its host result.
    x=torch.randn(2,128,32,device='cuda')
    work=x@x.transpose(-1,-2)
    first=finish()
    second=MultiscaleAttentionHierarchy._begin_metadata_transfer(
        holder,torch.tensor([2,9,4],device='cuda'))()
    assert first==[4,20,17] and second==[2,9,4]
    torch.cuda.synchronize()


@pytest.mark.parametrize('mixers',[('swa','swa'),('swa','global-rope'),('global-rope','swa'),('global-rope','global-rope')])
def test_multiscale_native_replay_gradients_and_optimizer(mixers):
    torch.set_num_threads(1);torch.manual_seed(741)
    c=argparse.Namespace(**json.loads(Path('configs/pg19-multiscale-swa-swa.json').read_text()));c.stage_mixers=list(mixers);c.compile=False;c.lambda_emit=0.;c.batch_size=2;c.length=256;c.group_size=3
    c.fused_regions=True;c.coarse_graph_cache=4;c.reward_graph_cache=2
    c.reward_graph_admission_hits=4;c.cuda_graph_reward=True;c.cuda_graph_selected=True
    name,native=next(iter(models(c,torch.device('cuda')).items()))
    for gate in native.gates:torch.nn.init.normal_(gate.weight,std=.05)
    fast=copy.deepcopy(native)
    # Disable only manual replay in the control; math and compilation match.
    graph=runtime(fast,c)
    opts=[make_optimizer(m,.001,1,weight_decay=.1) for m in (native,fast)]
    tokens=torch.randint(256,(2,256),device='cuda')
    a=torch.rand(2,3,256,device='cuda')<.6
    b=(torch.rand_like(a,dtype=torch.float32)<.4)&a
    # Same first masks with different second decisions must remain distinct.
    a[:,2]=a[:,1];b[:,2]=~b[:,1]&a[:,2]
    cases=[(a,b),(a,torch.zeros_like(b)),(torch.zeros_like(a),torch.zeros_like(b)),(a,b)]
    try:
        for aa,bb in cases:
            fast.load_state_dict(native.state_dict())
            for opt in opts:opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):r=native(tokens,3,actions=(aa,bb))
            r['loss'].backward()
            grads=[None if p.grad is None else p.grad.detach().clone() for p in native.parameters()]
            # Encoder/preparation ownership settles before four requests for
            # the middle region; five total calls are not sufficient warmup.
            for _ in range(8):
                opts[1].zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):s=fast(tokens,3,actions=(aa,bb),stage_backbone=graph)
                s['loss'].backward();graph.step_boundary()
            assert [g is None for g in grads]==[p.grad is None for p in fast.parameters()]
            want=torch.cat([g.float().flatten() for g in grads if g is not None])
            got=torch.cat([p.grad.float().flatten() for p in fast.parameters() if p.grad is not None])
            error=(got-want).norm()/want.norm().clamp_min(1e-12)
            assert error<.04,float(error)
            torch.testing.assert_close(r['byte_costs'],s['byte_costs'],atol=.03,rtol=.02)
            assert torch.equal(r['actions'][0],s['actions'][0]) and torch.equal(r['actions'][1],s['actions'][1])
            # Exact optimizer control isolates update correctness from BF16 loss rounding.
            for p,g in zip(fast.parameters(),grads):p.grad=None if g is None else g.clone()
            for opt in opts:opt.step()
            for p,q in zip(native.parameters(),fast.parameters()):
                torch.testing.assert_close(p,q,atol=1e-7,rtol=1e-6)
                for field in ('exp_avg','exp_avg_sq'):
                    if field in opts[0].state[p]:torch.testing.assert_close(opts[0].state[p][field],opts[1].state[q][field],atol=1e-7,rtol=1e-6)
        stats=graph.stats()
        assert stats['nested']['selected']['hits']>0
        assert stats['nested']['reward']['hits']>0
        assert stats['upstream']['hits']>0 and stats['result']['hits']>0
        assert stats['layout'] is None
        assert len(stats['levels'])==2 and stats['levels'][1]['hits']>0
        assert not hasattr(graph,'_graphs')  # No separate stage cache remains.
        assert stats['nested']['selected']['evictions']==0
    finally:graph.clear()


def test_per_level_sampling_rng_and_replay_replacement():
    torch.set_num_threads(1);torch.manual_seed(52)
    c=argparse.Namespace(**json.loads(Path('configs/pg19-multiscale-global-rope-global-rope.json').read_text()))
    c.compile=False;c.fused_regions=True;c.coarse_graph_cache=1;c.reward_graph_cache=1
    c.coarse_bucket_size=64;c.group_size=3
    native=next(iter(models(c,torch.device('cuda')).values()))
    fast=copy.deepcopy(native);graph=runtime(fast,c)
    for level in graph.levels:
        level.demand.cooldown=0;level.preparation_demand.cooldown=0
    for demand in graph.nested.demand.values():demand.cooldown=0
    try:
        for length,rate in [(128,.25),(192,.6),(128,.25)]:
            tokens=torch.randint(256,(2,length),device='cuda')
            a=torch.rand(2,3,length,device='cuda')<rate
            a[:,2]=a[:,1]  # Prefix duplicates still get independent later decisions.
            b=(torch.rand_like(a,dtype=torch.float32)<.4)&a
            for _ in range(7):
                fast.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):r=fast(tokens,3,actions=(a,b),stage_backbone=graph)
                r['loss'].backward();del r;graph.step_boundary()
        assert graph.levels[0].retirement.evictions>0
        assert graph.levels[1].retirement.evictions>0
        assert graph.levels[1].hits>0
        # With constant gate readouts, numerical differences cannot change masks;
        # equal RNG state proves capture/warmup did not consume exploration draws.
        for m in [native,fast]:
            for gate in m.gates:gate.weight.data.zero_()
        tokens=torch.randint(256,(2,128),device='cuda')
        for _ in range(8):
            states=[];out=[]
            for model,backend in [(native,None),(fast,graph)]:
                model.zero_grad(set_to_none=True);torch.cuda.manual_seed(144)
                with torch.autocast('cuda',dtype=torch.bfloat16):r=model(tokens,3,stage_backbone=backend)
                states.append(torch.cuda.get_rng_state());out.append([x.clone() for x in r['actions']])
                r['loss'].backward();del r
            assert torch.equal(states[0],states[1])
            assert all(torch.equal(x,y) for x,y in zip(*out))
            graph.step_boundary()
    finally:graph.clear()
