import copy
import numpy as np
import pytest
import torch
from experiments.tools.experiment import filter_all_nul_windows
from model.architecture.attention_hierarchy import AttentionHierarchy
from tests.attention_reference import cpu_attention
from experiments.tools.experiment import models


def test_nul_filter_preserves_mixed_and_short_windows():
    data=np.array([0,0,0,0,0,1,0,0,0],dtype=np.uint8)
    kept,excluded=filter_all_nul_windows(data,{0:4,4:4,8:1})
    assert kept=={4:4} and excluded==[0,8]
    assert data.tolist()==[0,0,0,0,0,1,0,0,0]


@pytest.mark.parametrize('optimized',[False,True])
@pytest.mark.parametrize('all_rejected',[False,True])
def test_fast_ceiling_skips_only_rejected_window_and_matches_gradient(optimized,all_rejected):
    torch.set_num_threads(1);torch.manual_seed(32)
    m=cpu_attention(AttentionHierarchy((1,1),dim=8,heads=2,window=4,post_depth=1,lambda_emit=.1,emission_ceiling=.5))
    m.optimize_routes=optimized;m.deduplicate_routes=True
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
    from experiments.tools.experiment import make_optimizer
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
