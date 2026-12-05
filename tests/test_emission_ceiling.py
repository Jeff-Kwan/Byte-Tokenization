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
def test_fast_ceiling_skips_only_rejected_window_and_matches_gradient(optimized,all_rejected):
    torch.set_num_threads(1);torch.manual_seed(32)
    m=cpu_attention(AttentionHierarchy((1,1),dim=8,heads=2,window=4,post_depth=1,lambda_emit=.1,emission_ceiling=.5))
    m.optimize_routes=optimized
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
    assert decoded==([] if all_rejected else [[0,1], [0,0,1,1]])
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
    from model.runtime.fixed_regions import ResultGraphs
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
    assert runtime.cache.stats()['calls']==3
    torch.testing.assert_close(seen[0][0],seen[1][0],rtol=0,atol=0)
    for a,b in zip(seen[0][1],seen[1][1]):torch.testing.assert_close(a,b,rtol=0,atol=0)


def test_single_route_joint_loss_keeps_unused_gate_gradient_none():
    from model.runtime.fixed_regions import ResultGraphs
    model=AttentionHierarchy((1,1),dim=8,heads=2,window=4,lambda_emit=.1)
    logits=torch.zeros(2,1,8,requires_grad=True)
    selected=torch.ones(2,1,8,requires_grad=True)
    policy=(logits,torch.zeros_like(logits,dtype=torch.bool),torch.ones_like(logits,dtype=torch.bool))
    result=ResultGraphs(model)(torch.zeros(2,1,8,256),selected,selected.detach(),[policy],True)
    result['loss'].backward()
    assert logits.grad is None and selected.grad is not None


@pytest.mark.parametrize('ceiling',[None,1.,.5,.1])
def test_truncate_keeps_earliest_budget_per_trajectory(ceiling):
    from model.objective.routed import ceiling_masks
    torch.manual_seed(64)
    eligible=torch.rand(3,3,7)>.3
    eligible[2]=False
    actions=(torch.rand_like(eligible,dtype=torch.float)>.2)&eligible
    before=actions.clone();state=torch.get_rng_state()
    executed,rejected=ceiling_masks(actions,eligible,ceiling,mode='truncate')
    expected=torch.zeros_like(actions)
    for b in range(3):
        for g in range(3):
            positions=actions[b,g].nonzero().flatten()
            k=len(positions) if ceiling is None else int((eligible[b,g].sum()*ceiling).floor())
            expected[b,g,positions[:k]]=True
    assert rejected is None and torch.equal(executed,expected)
    assert torch.equal(before,actions) and torch.equal(state,torch.get_rng_state())
    assert not executed.requires_grad


@pytest.mark.parametrize('optimized',[False,True])
@pytest.mark.parametrize('ceiling',[.5,.01])
def test_truncated_execution_scores_original_samples_and_preserves_gradients(optimized,ceiling):
    from model.objective.routed import ceiling_masks,routing_loss
    from model.runtime.native_variable import NativeVariableRegions
    torch.manual_seed(53)
    m=cpu_attention(AttentionHierarchy((1,1),dim=8,heads=2,window=4,post_depth=1,
        lambda_emit=.1,lambda_gate_softplus=.01,lambda_gate_confidence=.1,
        emission_ceiling=ceiling,emission_ceiling_mode='truncate',latent_ntp='dense'))
    m.optimize_routes=optimized
    reference=copy.deepcopy(m);reference.emission_ceiling=None
    x=torch.randint(256,(2,16));actions=torch.zeros(2,2,16,dtype=torch.bool)
    actions[0,0]=True;actions[0,1,::3]=True
    actions[1,0,::2]=True;actions[1,1,8:]=True
    executed,_=ceiling_masks(actions,torch.ones_like(actions),ceiling,mode='truncate')
    # Independent composition: NTP/rewards from executed masks, REINFORCE log
    # probabilities from raw actions; penalties depend on original logits.
    reference._routing_objective=lambda costs,policies:routing_loss(costs,
        policies[0][0],actions,policies[0][2],routing_decay=reference.routing_decay)
    runtime=NativeVariableRegions(m) if optimized else None
    try:
        got=m(x,2,actions=(actions,),stage_backbone=runtime)
        want=reference(x,2,actions=(executed,))
        assert torch.equal(got['actions'][0],actions)
        assert got['prediction_windows']==2 and got['prediction_active'] is None
        assert got['executed_routes']==4
        for key in ('byte_costs','loss','latent_ntp_loss','latent_ntp_pairs'):
            torch.testing.assert_close(got[key],want[key],atol=2e-6,rtol=2e-5)
        got['loss'].backward();want['loss'].backward()
        for (name,p),q in zip(m.named_parameters(),reference.parameters()):
            assert (p.grad is None)==(q.grad is None),name
            if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=2e-6,rtol=3e-4,msg=name)
        if ceiling==.01:
            for module in (m.pooling,m.stages[1],m.latent_predictor):
                assert all(p.grad is None for p in module.parameters())
        # Evaluation ignores the cap, even with explicit dense action masks.
        m.eval();reference.eval()
        with torch.no_grad():
            torch.testing.assert_close(m(x,2,actions=(actions,))['byte_costs'],
                reference(x,2,actions=(actions,))['byte_costs'])
    finally:
        if runtime is not None:runtime.clear()


def test_truncated_reinforce_matches_exact_expected_cost_gradient():
    import itertools
    from model.objective.routed import ceiling_masks,routing_loss
    # Two independent trajectories, two causal decisions and three byte costs.
    # The second original emission is removed after spending K=1.
    z=torch.tensor([-.4,.7],dtype=torch.float64,requires_grad=True)
    masks=torch.tensor(list(itertools.product([False,True],repeat=4))).reshape(-1,2,2)
    eligible=torch.ones_like(masks)
    capped,_=ceiling_masks(masks,eligible,.5,mode='truncate')
    weights=torch.where(masks,z.sigmoid(),1-z.sigmoid()).flatten(1).prod(-1)
    costs=torch.stack((torch.zeros_like(capped[...,0],dtype=z.dtype),
                       1.-.3*capped[...,0],
                       2.-.7*capped[...,0]-.2*capped[...,1]),-1).to(z.dtype)
    logits=torch.nn.functional.pad(z,(0,1)).expand(len(masks),2,3)
    actions=torch.nn.functional.pad(masks,(0,1))
    surrogate=sum(weights[i].detach()*routing_loss(costs[i:i+1],logits[i:i+1],
        actions[i:i+1],routing_decay=1.) for i in range(len(masks)))
    exact=(weights*costs.mean((-2,-1))).sum()
    torch.testing.assert_close(torch.autograd.grad(surrogate,z)[0],torch.autograd.grad(exact,z)[0],atol=1e-8,rtol=1e-6)


def test_ceiling_mode_configuration_default_and_selection():
    from experiments.tools.config import normalize_config
    base=dict(output='unused',layers_per_scale=[[1,1]],width=8,head_dim=4)
    assert normalize_config(base).emission_ceiling_mode=='skip'
    config=normalize_config(dict(base,emission_ceiling_mode='truncate'))
    model=next(iter(models(config,'cpu').values()))
    assert model.emission_ceiling_mode=='truncate'
    with pytest.raises(ValueError,match='ceiling mode'):
        normalize_config(dict(base,emission_ceiling_mode='invalid'))
