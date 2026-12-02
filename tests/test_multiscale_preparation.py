"""CPU credit-assignment oracle and small three-scale functional controls."""
import argparse,copy,itertools,types
import pytest
import torch
from torch.nn import functional as F
from experiments.experiment import models
from experiments.hierarchy_readiness import config
from model.local_attention import LocalAttention
from model.global_attention import GlobalAttention
from model.routed import routing_loss


@pytest.fixture(scope='module',autouse=True)
def one_cpu_thread():
    previous=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def cpu_attention(model):
    for module in model.modules():
        if isinstance(module,LocalAttention) and not isinstance(module,GlobalAttention):
            module.prepare=lambda *args:None
            slopes=module.slopes
            window=module.window
            def attention(q,k,v,*,block_mask=None,score_mod=None,slopes=slopes,window=window):
                n=q.size(-2);i=torch.arange(n);delta=i[None,:]-i[:,None]
                bias=slopes[:,None,None]*delta
                bias=bias.masked_fill((delta>0)|(delta<=-window),float('-inf'))
                return F.scaled_dot_product_attention(q,k,v,attn_mask=bias)
            module.attention=attention
    return model


def configuration(mixers=('swa','swa')):
    c=config();c.emission_ceiling=None;c.layers_per_scale=[[1,1,2]];c.width=32;c.head_dim=16
    c.coarse_width=None;c.scale_widths=[32,64,128];c.post_scale_layers=[1,1]
    c.stage_mixers=list(mixers);c.coarse_mixer='swa';c.scale_integration='film'
    c.compile=False;c.fused_regions=False;c.group_size=3;c.coarse_bucket_size=128
    c.lambda_emit=0.;c.lambda_gate_confidence=0.;c.lambda_count_advantage=0.
    return c


@pytest.mark.parametrize('mixers',list(itertools.product(('swa','global-rope'),repeat=2)))
def test_multiscale_factory_and_causal_empty_paths(mixers):
    c=configuration(mixers);torch.manual_seed(14)
    name,m=next(iter(models(c,torch.device('cpu')).items()));cpu_attention(m)
    assert tuple(m.scale_widths)==(32,64,128)
    for index,kind in enumerate(mixers,1):
        assert isinstance(m.stages[index][0].attention,GlobalAttention)==(kind=='global-rope')
    assert isinstance(m.middle_post[0].attention,GlobalAttention)==(mixers[0]=='global-rope')
    assert not isinstance(m.stages[0][0].attention,GlobalAttention)
    tokens=torch.randint(256,(1,8));a=torch.tensor([[[0,1,0,1,0,1,0,0]]],dtype=torch.bool)
    b=torch.tensor([[[0,0,0,1,0,0,0,0]]],dtype=torch.bool)
    m.eval()
    with torch.no_grad():
        r=m(tokens,1,actions=(a,b));changed=tokens.clone();changed[:,5:]=(changed[:,5:]+77)%256
        s=m(changed,1,actions=(a,b))
        torch.testing.assert_close(r['logits'][...,:5,:],s['logits'][...,:5,:])
        for aa,bb in [(a,torch.zeros_like(b)),(torch.zeros_like(a),torch.zeros_like(b))]:
            out=m(tokens,1,actions=(aa,bb));assert torch.isfinite(out['byte_loss'])
    restored=next(iter(models(c,torch.device('cpu')).values()));restored.load_state_dict(m.state_dict())
    assert type(restored.stages[2][0].attention)==type(m.stages[2][0].attention)


def test_joint_two_gate_reinforce_matches_exact_expected_cost_gradient():
    # Each time has three feasible organizations: skip, middle only, top emit.
    # Gate1 probability/state depends on gate0 history and a shared parameter.
    theta=torch.tensor(.23,dtype=torch.float64,requires_grad=True)
    phi=torch.tensor(-.31,dtype=torch.float64,requires_grad=True)
    trajectories=[]
    for choices in itertools.product(range(3),repeat=2):
        a=torch.tensor([x>0 for x in choices]+[False])
        b=torch.tensor([x==2 for x in choices]+[False])
        z0=theta*torch.tensor([1.,1.4,.8],dtype=torch.float64)
        z1=phi+theta*torch.tensor([.4+int(a[0]),.4+int(a[:2].sum()),0.],dtype=torch.float64)
        p0=z0.sigmoid();p1=z1.sigmoid()
        probability=torch.ones((),dtype=torch.float64)
        for t in range(2):
            probability=probability*(p0[t] if a[t] else 1-p0[t])
            if a[t]:probability=probability*(p1[t] if b[t] else 1-p1[t])
        costs=torch.tensor([0.,2.+.8*int(a[0])-.6*int(b[0]),
                            3.-.5*int(a[0])+.7*int(a[1])-.9*int(b[1])-.3*int(b[0])],dtype=torch.float64)
        trajectories.append((probability,z0,z1,a,b,costs))
    exact=sum(p*c.mean() for p,_,_,_,_,c in trajectories)
    expected=torch.autograd.grad(exact,(theta,phi),retain_graph=True)
    surrogate=theta.new_zeros(())
    for left,right in itertools.product(trajectories,repeat=2):
        pair=(left,right);costs=torch.stack([r[5] for r in pair])[None]
        z0=torch.stack([r[1] for r in pair])[None];z1=torch.stack([r[2] for r in pair])[None]
        a=torch.stack([r[3] for r in pair])[None];b=torch.stack([r[4] for r in pair])[None]
        loss=routing_loss(costs,z0,a,torch.ones_like(a),routing_decay=1.)
        loss=loss+routing_loss(costs,z1,b,a,routing_decay=1.)
        surrogate=surrogate+left[0].detach()*right[0].detach()*loss
    got=torch.autograd.grad(surrogate,(theta,phi))
    for a,b in zip(got,expected):torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)
    assert abs(float(expected[1]))>1e-4


@pytest.mark.parametrize('pooling',['projected-attention-only','mean','mean-query-attention'])
def test_fast_multiscale_matches_explicit_selected_ntp_and_both_policies(pooling):
    c=configuration();c.lambda_emit=.5;c.lambda_emit_levels=[.2,.7];c.emit_penalty_power=2;c.pooling=pooling
    if pooling=='mean':c.scale_widths=[32,32,32]
    torch.manual_seed(92);_,ref=next(iter(models(c,torch.device('cpu')).items()));cpu_attention(ref)
    for gate in ref.gates:torch.nn.init.normal_(gate.weight,std=.05)
    fast=copy.deepcopy(ref);fast.single_route_ntp=True;fast.deduplicate_routes=True
    ref.single_route_ntp=False;ref.deduplicate_routes=False
    policies={};objective=ref._routing_objective
    def record(self,costs,p):
        policies['p']=p
        return objective(costs,p)
    ref._routing_objective=types.MethodType(record,ref)
    opts=[torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.1) for m in (ref,fast)]
    x=torch.randint(256,(2,8));a=torch.tensor([[[1,0,1,0,1,0,1,0],[1,1,0,1,0,1,0,0],[1,1,0,1,0,1,0,0]]]*2,dtype=torch.bool)
    b=a.clone();b[:,:,::2]=False;b[:,2]=b[:,1]
    for aa,bb in [(a,b),(a,torch.zeros_like(b)),(torch.zeros_like(a),torch.zeros_like(b))]:
        for opt in opts:opt.zero_grad(set_to_none=True)
        original=ref(x,3,actions=(aa,bb));candidate=fast(x,3,actions=(aa,bb))
        torch.testing.assert_close(original['byte_costs'],candidate['byte_costs'],atol=2e-6,rtol=2e-5)
        # Independently decode route0: subtracting a full-group CE graph would
        # materialize zero gradients for modules used only by reward routes.
        selected=ref(x,1,actions=(aa[:,:1],bb[:,:1]),threshold=.5)
        terms=policies['p']
        penalty=sum(weight*((z.sigmoid()*e).sum((-2,-1))/e.sum((-2,-1)).clamp_min(1)).square().mean()
                    for weight,(z,_,e) in zip((.2,.7),terms))
        loss=selected['byte_costs'].mean()+original['route_loss']+penalty
        loss.backward();candidate['loss'].backward()
        for (name,p),q in zip(ref.named_parameters(),fast.parameters()):
            assert (p.grad is None)==(q.grad is None),name
            if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=3e-6,rtol=3e-4,msg=lambda s:name+': '+s)
        for opt in opts:opt.step()
        for p,q in zip(ref.parameters(),fast.parameters()):
            torch.testing.assert_close(p,q,atol=3e-6,rtol=3e-4)
            for k in ('exp_avg','exp_avg_sq'):
                if k in opts[0].state[p]:torch.testing.assert_close(opts[0].state[p][k],opts[1].state[q][k],atol=3e-6,rtol=3e-4)


def test_middle_policy_endpoint_credit_and_upstream_gradients():
    c=configuration();c.single_route_ntp=False
    torch.manual_seed(65);m=next(iter(models(c,torch.device('cpu')).values()));cpu_attention(m)
    for gate in m.gates:torch.nn.init.normal_(gate.weight,std=.1)
    saved={};original=m._routing_objective
    def record(self,costs,policies):
        saved['policies']=policies
        return original(costs,policies)
    m._routing_objective=types.MethodType(record,m)
    native=[];hook=m.gates[1].register_forward_hook(lambda mod,args,out:native.append(out))
    x=torch.randint(256,(1,8))
    a=torch.tensor([[[1,0,1,0,1,0,0,1],[0,1,0,1,0,1,0,0],[1,1,0,0,1,0,0,0]]],dtype=torch.bool)
    b=a.clone();b[:,:,::2]=False
    out=m(x,3,actions=(a,b));hook.remove()
    p0,p1=saved['policies']
    assert torch.equal(p1[2],a) and torch.equal(p1[1],b)
    midloss=routing_loss(out['byte_costs'],*p1,routing_decay=c.routing_decay)
    got=torch.autograd.grad(midloss,native[0],retain_graph=True)[0].squeeze(-1)
    expected=torch.zeros_like(got);cost=out['byte_costs'].detach();length=cost.size(-1)
    logits=native[0].squeeze(-1)
    for route in range(3):
        for j,t in enumerate(a[0,route].nonzero().flatten().tolist()):
            if t==length-1:continue
            future=cost.new_zeros(())
            for s in range(t+1,length):
                peers=(cost[0,:,s].sum()-cost[0,route,s])/2
                future=future+c.routing_decay**(s-t-1)*(cost[0,route,s]-peers)
            expected[0,route,j]=future/length*(b[0,route,t].float()-logits[0,route,j].sigmoid())/3
    torch.testing.assert_close(got,expected,atol=2e-7,rtol=2e-4)
    grad=torch.autograd.grad(midloss,[m.pooling[0].value.weight,m.stages[1][0].attention.qkv.weight,
                                    m.gates[0].weight,m.stages[2][0].attention.qkv.weight],allow_unused=True)
    assert grad[0] is not None and grad[0].norm()>0
    assert grad[1] is not None and grad[1].norm()>0
    assert grad[2] is None and grad[3] is None


def test_decoder_depth_order_is_middle_then_byte():
    c=configuration();c.post_scale_layers=[2,1]
    m=next(iter(models(c,torch.device('cpu')).values()))
    assert len(m.middle_post)==3 and len(m.post)==1


def test_per_scale_penalty_factory_validation_and_reload():
    c=configuration();c.lambda_emit_levels=[.1,.3];c.emit_penalty_power=2
    model=next(iter(models(c,'cpu').values()))
    assert model.lambda_emit_levels==(.1,.3)
    restored=next(iter(models(c,'cpu').values()));restored.load_state_dict(model.state_dict())
    assert restored.lambda_emit_levels==model.lambda_emit_levels
    for weights in ([.1], [.1,.2,.3],[-.1,.2],[float('nan'),.2],[.1,float('inf')]):
        c.lambda_emit_levels=weights
        with pytest.raises(ValueError):models(c,'cpu')
    c.lambda_emit_levels=[.1,.2];c.count_standardized_advantage=True
    with pytest.raises(ValueError,match='efficiency modulation'):models(c,'cpu')
