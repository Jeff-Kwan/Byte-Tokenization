import copy
import numpy as np
import pytest
import torch
from experiments.data import filter_all_nul_windows
from model.architecture.attention_hierarchy import AttentionHierarchy
from tests.attention_reference import cpu_attention
from experiments.tools.model_factory import models


def test_nul_filter_preserves_mixed_and_short_windows():
    data=np.array([0,0,0,0,0,1,0,0,0],dtype=np.uint8)
    kept,excluded=filter_all_nul_windows(data,{0:4,4:4,8:1})
    assert kept=={4:4} and excluded==[0,8]
    assert data.tolist()==[0,0,0,0,0,1,0,0,0]


@pytest.mark.parametrize('optimized',[False,True])
@pytest.mark.parametrize('all_rejected',[False,True])
@pytest.mark.parametrize('dedup',[False,True])
def test_fast_ceiling_skips_only_rejected_window_and_matches_gradient(optimized,all_rejected,dedup):
    torch.set_num_threads(1);torch.manual_seed(32)
    m=cpu_attention(AttentionHierarchy((1,1),dim=8,heads=2,window=4,post_depth=1,lambda_emit=.1,emission_ceiling=.5))
    m.optimize_routes=optimized;m.deduplicate_routes=dedup
    ref=copy.deepcopy(m);ref.emission_ceiling=None
    x=torch.randint(256,(2,8));a=torch.zeros(2,3,8,dtype=torch.bool)
    a[0,0,::2]=True;a[0,1,1::2]=True;a[0,2,::3]=True;a[1]=True
    if all_rejected:a[0]=True
    decoded=[];original=m._packed_route_objective
    def record(tokens,fine,rows,masks,*args,**kwargs):
        decoded.append(rows.tolist());assert int(masks.sum(-1).max())<=4
        assert not masks[rows==1].any()  # Rejected padding never emits.
        return original(tokens,fine,rows,masks,*args,**kwargs)
    m._packed_route_objective=record
    result=m(x,3,actions=(a,));assert result['prediction_active'].tolist()==([False,False] if all_rejected else [True,False])
    assert decoded==([] if all_rejected else [[0,1], [0,0] if dedup else [0,0,1,1]])
    if not all_rejected:
        assert not result['byte_costs'][1].any()
    h,z=ref.encode_policy_level(0,x);e=torch.ones_like(a);policy=(z.expand_as(a),a,e)
    penalty=ref._emission_penalty([policy])
    expected=penalty if all_rejected else .5*(ref(x[:1],3,actions=(a[:1],))['loss']-ref._emission_penalty([(policy[0][:1],a[:1],e[:1])]))+penalty
    result['loss'].backward();expected.backward()
    torch.testing.assert_close(result['loss'],expected)
    for (name,p),q in zip(m.named_parameters(),ref.parameters()):
        assert (p.grad is None)==(q.grad is None),name
        if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=2e-6,rtol=2e-4)
    from experiments.tools.optimizer import make_optimizer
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


def test_joint_loss_ceiling_mask_keeps_one_signature_and_matches_gradients():
    from model.runtime.region_graph import ResultGraphs
    torch.manual_seed(18)
    model=AttentionHierarchy((1,1),dim=8,heads=2,window=4,lambda_emit=.1)
    runtime=ResultGraphs(model)
    z=torch.randn(2,1,8)
    actions=torch.rand(2,3,8)>.5
    eligible=torch.ones(2,1,8,dtype=torch.bool).expand_as(actions)
    costs=torch.rand(2,3,8)
    selected=torch.rand(2,1,8)
    scores=torch.zeros(2,1,8,256)
    seen=[]
    for active in (None,torch.ones(2,dtype=torch.bool),torch.tensor([True,False])):
        logits=z.clone().requires_grad_();ntp=selected.clone().requires_grad_()
        policy=(logits.expand_as(actions),actions,eligible)
        out=runtime(scores,ntp,costs,[policy],False,prediction_active=active)
        grads=torch.autograd.grad(out['loss'],(ntp,logits))
        reference_logits=z.clone().requires_grad_();reference_ntp=selected.clone().requires_grad_()
        loss,*_=model._loss_terms(costs,[(reference_logits.expand_as(actions),actions,eligible)],
                                 reference_ntp.mean(),prediction_active=active)
        expected=torch.autograd.grad(loss,(reference_ntp,reference_logits))
        torch.testing.assert_close(out['loss'],loss)
        for actual,ref in zip(grads,expected):torch.testing.assert_close(actual,ref)
        seen.append((out['loss'].detach(),grads))
    assert len(runtime.cache.allocations)==1
    torch.testing.assert_close(seen[0][0],seen[1][0],rtol=0,atol=0)
    for a,b in zip(seen[0][1],seen[1][1]):torch.testing.assert_close(a,b,rtol=0,atol=0)


def test_single_route_joint_loss_keeps_unused_gate_gradient_none():
    from model.runtime.region_graph import ResultGraphs
    model=AttentionHierarchy((1,1),dim=8,heads=2,window=4,lambda_emit=.1)
    logits=torch.zeros(2,1,8,requires_grad=True)
    selected=torch.ones(2,1,8,requires_grad=True)
    policy=(logits,torch.zeros_like(logits,dtype=torch.bool),torch.ones_like(logits,dtype=torch.bool))
    result=ResultGraphs(model)(torch.zeros(2,1,8,256),selected,selected.detach(),[policy],True)
    result['loss'].backward()
    assert logits.grad is None and selected.grad is not None
