import copy
import numpy as np
import pytest
import torch
from experiments.experiment import filter_all_nul_windows
from model.attention_hierarchy import AttentionHierarchy
from tests.test_multiscale_preparation import cpu_attention, configuration
from experiments.experiment import models


def test_nul_filter_preserves_mixed_and_short_windows():
    data=np.array([0,0,0,0,0,1,0,0,0],dtype=np.uint8)
    kept,excluded=filter_all_nul_windows(data,{0:4,4:4,8:1})
    assert kept=={4:4} and excluded==[0,8]
    assert data.tolist()==[0,0,0,0,0,1,0,0,0]


@pytest.mark.parametrize('optimized',[False,True])
@pytest.mark.parametrize('all_rejected',[False,True])
def test_fast_ceiling_skips_only_rejected_window_and_matches_gradient(optimized,all_rejected):
    torch.set_num_threads(1);torch.manual_seed(32)
    m=cpu_attention(AttentionHierarchy((1,1),dim=8,heads=2,window=4,post_depth=1,
        emission_gate='linear',lambda_emit=.1,emit_penalty_power=2,
        count_standardized_advantage=False,lambda_count_advantage=0,efficiency_normalization='mean',emission_ceiling=.5))
    m.single_route_ntp=True;m.optimize_routes=optimized;m.deduplicate_routes=True
    ref=copy.deepcopy(m);ref.emission_ceiling=None
    x=torch.randint(256,(2,8));a=torch.zeros(2,3,8,dtype=torch.bool);a[0,:,::2]=True;a[1]=True
    if all_rejected:a[0]=True
    decoded=[];original=m._packed_route_objective
    def record(tokens,fine,rows,masks,*args,**kwargs):
        decoded.extend(rows.tolist());assert int(masks.sum(-1).max())<=4
        return original(tokens,fine,rows,masks,*args,**kwargs)
    m._packed_route_objective=record
    result=m(x,3,actions=(a,));assert result['prediction_active'].tolist()==([False,False] if all_rejected else [True,False])
    assert decoded==([] if all_rejected else [0])
    h,z=ref.encode_policy_level(0,x);e=torch.ones_like(a);policy=(z.expand_as(a),a,e)
    penalty=ref._emission_penalty([policy])
    expected=penalty if all_rejected else .5*(ref(x[:1],3,actions=(a[:1],))['loss']-ref._emission_penalty([(policy[0][:1],a[:1],e[:1])]))+penalty
    result['loss'].backward();expected.backward()
    torch.testing.assert_close(result['loss'],expected)
    for (name,p),q in zip(m.named_parameters(),ref.parameters()):
        assert (p.grad is None)==(q.grad is None),name
        if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=2e-6,rtol=2e-4)
    from experiments.experiment import make_optimizer
    opts=[make_optimizer(model,.0001,1.,weight_decay=.1) for model in (m,ref)]
    for opt in opts:opt.step()
    for p,q in zip(m.parameters(),ref.parameters()):
        torch.testing.assert_close(p,q,atol=2e-6,rtol=2e-4)
        for key in ('exp_avg','exp_avg_sq'):
            if key in opts[0].state[p]:torch.testing.assert_close(opts[0].state[p][key],opts[1].state[q][key],atol=2e-6,rtol=2e-4)
    # Inference always includes all windows, including full emission.
    m.eval();decoded.clear();m._packed_route_objective=original
    with torch.no_grad():out=m(x,3,actions=(a,))
    assert out.get('prediction_active') is None


@pytest.mark.parametrize('reject_upper',[False,True])
def test_three_scale_ceiling_filters_before_downstream_decode(reject_upper):
    torch.set_num_threads(1);c=configuration();c.emission_ceiling=.5;c.lambda_emit=.1;c.emit_penalty_power=2
    c.single_route_ntp=True;c.deduplicate_routes=True
    m=cpu_attention(next(iter(models(c,'cpu').values())))
    x=torch.randint(256,(2,8));a=torch.zeros(2,3,8,dtype=torch.bool);a[:,:,::2]=True
    b=torch.zeros_like(a);b[:,:,::4]=True
    if reject_upper:b[1]=a[1]
    else:a[1]=True
    decoded=[];original=m.decode_nested
    def record(tokens,fine,middle,first,second,*args):
        decoded.append(tokens.size(0));assert not (tokens==x[1]).all(-1).any()
        return original(tokens,fine,middle,first,second,*args)
    m.decode_nested=record;out=m(x,3,actions=(a,b));out['loss'].backward()
    assert out['prediction_active'].tolist()==[True,False]
    assert decoded==[1]
    assert m.gates[0].weight.grad is not None


@pytest.mark.compile
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA replay')
def test_ceiling_replay_mixed_all_rejected_and_revisit(tmp_path):
    import argparse,json
    from pathlib import Path
    from experiments.hierarchy_readiness import runtime
    from experiments.experiment import make_optimizer
    torch.set_num_threads(1)
    c=argparse.Namespace(**json.loads(Path('configs/pg19-hierarchy-128d-p01-window-penalty.json').read_text()))
    c.batch_size=2;c.length=256;c.coarse_bucket_size=128;c.emission_ceiling=.5
    torch.manual_seed(321);native=next(iter(models(c,'cuda').values()));fast=next(iter(models(c,'cuda').values()));fast.load_state_dict(native.state_dict())
    from experiments.training_telemetry import TrainingTelemetry
    tracker=TrainingTelemetry(tmp_path/'events.jsonl',model_name='fast')
    fast.training_observer=tracker
    graph=runtime(fast,c);opts=[make_optimizer(m,.0001,1.,weight_decay=.1) for m in (native,fast)]
    x=torch.randint(256,(2,256),device='cuda');a=torch.zeros(2,3,256,dtype=torch.bool,device='cuda');a[:,:,::4]=True
    mixed=a.clone();mixed[1]=True
    try:
        for step,masks in enumerate([a]*6+[mixed]*6+[torch.ones_like(a)]*2+[a]*2,1):
            tracker.begin(step,[dict(batch_row=i,source_byte_offset=i*256) for i in range(2)])
            fast.load_state_dict(native.state_dict());opts[1].load_state_dict(copy.deepcopy(opts[0].state_dict()))
            outputs=[]
            for m,opt,adapter in zip((native,fast),opts,(None,graph)):
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):result=m(x,3,actions=(masks,),stage_backbone=adapter)
                result['loss'].backward();outputs.append(result['loss'].detach())
            torch.testing.assert_close(*outputs,atol=.03,rtol=.01)
            for (name,p),q in zip(native.named_parameters(),fast.parameters()):
                assert (p.grad is None)==(q.grad is None),name
                if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=.003,rtol=.06)
            for opt in opts:opt.step()
            graph.step_boundary();del result
        assert graph.stats()['selected']['hits']>0
        assert tracker.summary()['windows_examined']==32
        assert tracker.summary()['windows_skipped']==10
        assert tracker.summary()['padded_coarse_token_volume']['selected_level0']>0
        tracker.flush();assert len((tmp_path/'events.jsonl').read_text().splitlines())==10
    finally:graph.clear()
