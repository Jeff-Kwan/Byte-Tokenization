"""Next-patch alignment, target detachment and selected-route integration."""
import copy
import pytest
import torch
from torch.nn import functional as F
from model.objective.latent_ntp import LatentNTP, latent_loss
from model.architecture.attention_hierarchy import AttentionHierarchy
from model.architecture.pooling import MeanPool
from model.runtime.routed_execution import ceiling_decode
from experiments.tools.metrics import Metrics
from tests.attention_reference import cpu_attention

@pytest.mark.parametrize('kind',['dense','low_rank'])
@pytest.mark.parametrize('target',['next','residual'])
def test_formula_target_detach_and_pair_masks(kind,target):
    torch.manual_seed(41)
    head=LatentNTP(8,kind,target=target)
    c=torch.randn(3,5,8,requires_grad=True);z=torch.randn_like(c,requires_grad=True)
    counts=torch.tensor([4,2,0]); stats=head(c,z,counts)
    predictions=head.project(head.norm(c[:,:-1]))
    expected_targets=z.detach()[:,1:]
    if target=='residual':expected_targets=expected_targets-z.detach()[:,:-1]
    expected=torch.cat((F.smooth_l1_loss(predictions[0,:3].float(),expected_targets[0,:3],reduction='none').flatten(),
                        F.smooth_l1_loss(predictions[1,:1].float(),expected_targets[1,:1],reduction='none').flatten())).mean()
    torch.testing.assert_close(latent_loss(stats),expected)
    assert stats[:,1].tolist()==[3,1,0]
    latent_loss(stats).backward()
    assert z.grad is None and c.grad.abs().sum()>0
    assert c.grad[0,3:].count_nonzero()==0 and c.grad[2].count_nonzero()==0
    assert all(p.grad is not None for p in head.parameters())
    assert latent_loss(head(c.detach(),z.detach(),torch.zeros(3,dtype=torch.long))).item()==0

def model(kind='none',target='next'):
    return cpu_attention(AttentionHierarchy((1,1),dim=8,heads=1,window=8,
        pooling_factory=MeanPool,post_depth=1,latent_ntp=kind,lambda_latent_ntp=.1,latent_ntp_target=target))

@pytest.mark.parametrize('kind',['dense','low_rank'])
def test_pipeline_rewards_gradients_optimizer_and_checkpoint(kind):
    torch.manual_seed(7);base=model();original=copy.deepcopy(base)
    fast=model(kind,target='residual');fast.load_state_dict(base.state_dict(),strict=False)
    tokens=torch.randint(0,256,(2,16));actions=torch.zeros(2,2,16,dtype=torch.bool)
    actions[:,:,3::4]=True;actions[1,:,7::8]=False
    a=original(tokens,actions=(actions,));b=fast(tokens,actions=(actions,))
    torch.testing.assert_close(a['byte_costs'],b['byte_costs'])
    torch.testing.assert_close(a['route_loss'],b['route_loss'])
    torch.testing.assert_close(b['loss']-a['loss'], .1*b['latent_ntp_loss'])
    assert b['latent_ntp_pairs'].item()==4
    b['loss'].backward()
    assert all(p.grad is not None for p in fast.latent_predictor.parameters())
    assert fast.pool_norms[0].weight.grad.abs().sum()>0
    opt=torch.optim.AdamW(fast.parameters(),lr=1e-3);opt.step()
    loaded=model(kind,target='residual');loaded.load_state_dict(fast.state_dict())
    metrics=Metrics(None,details=False);metrics.add(b,tokens);got=metrics.summary()
    assert got['latent_ntp_pairs']==4 and got['latent_ntp_loss']==pytest.approx(b['latent_ntp_loss'].item())
    fast.eval()
    assert 'latent_ntp_loss' not in fast(tokens,actions=(actions,))
    # Disabled constructor consumes exactly the same random draws as explicit none.
    torch.manual_seed(8);x=model();r=torch.get_rng_state();torch.manual_seed(8);y=model('none')
    assert torch.equal(r,torch.get_rng_state()) and x.state_dict().keys()==y.state_dict().keys()

def test_selected_latent_costs_and_ceiling():
    m=model('dense');tokens=torch.randint(0,256,(2,16));fine=torch.randn(2,1,16,8,requires_grad=True)
    rows=torch.arange(2);masks=torch.zeros(2,16,dtype=torch.bool);masks[:,3::4]=True
    native=m._packed_route_objective(tokens,fine,rows,masks,lambda i,x:m.stages[i](x),False,slots=4,identity_rows=True)
    output=ceiling_decode(m,lambda keep:native,rows,torch.tensor([False,True]),16,pad=True)
    assert output[2][1].count_nonzero()==0 and output[1][1].count_nonzero()==0
    empty=ceiling_decode(m,lambda _:pytest.fail('rejected batch executed'),rows,torch.ones(2,dtype=torch.bool),16,pad=True)
    assert latent_loss(empty[2]).item()==0
    for n in (0,1):
        masks.zero_()
        if n:masks[:,3]=True
        out=m._packed_route_objective(tokens,fine,rows,masks,lambda i,x:m.stages[i](x),False,slots=n,identity_rows=True)
        assert latent_loss(out[2]).item()==0

def test_config_rejects_baseline_auxiliary():
    from experiments.tools.config import normalize_config
    c=normalize_config(dict(output='unused',layers_per_scale=[[1,1]],latent_ntp='low_rank',width=8,head_dim=8))
    assert c.lambda_latent_ntp==.1
    with pytest.raises(ValueError):normalize_config(dict(layers_per_scale=[[2]],latent_ntp='dense'))

def test_native_adapter_joint_result_and_sampling_rng():
    from model.runtime.native_variable import NativeVariableRegions
    torch.manual_seed(12);a=model('dense');b=copy.deepcopy(a);b.optimize_routes=True
    adapter=NativeVariableRegions(b)
    tokens=torch.randint(0,256,(2,16));actions=torch.zeros(2,2,16,dtype=torch.bool);actions[:,:,3::4]=True
    ra=a(tokens,actions=(actions,));rb=b(tokens,actions=(actions,),stage_backbone=adapter)
    torch.testing.assert_close(ra['loss'],rb['loss'])
    ra['loss'].backward();rb['loss'].backward()
    oa=torch.optim.AdamW(a.parameters(),lr=1e-3);ob=torch.optim.AdamW(b.parameters(),lr=1e-3)
    for (n,p),(k,q) in zip(a.named_parameters(),b.named_parameters()):
        assert n==k and (p.grad is None)==(q.grad is None)
        if p.grad is not None:torch.testing.assert_close(p.grad,q.grad)
    oa.step();ob.step()
    for p,q in zip(a.parameters(),b.parameters()):torch.testing.assert_close(p,q)
    original=model();enabled=model('dense');enabled.load_state_dict(original.state_dict(),strict=False)
    state=torch.get_rng_state();out1=original(tokens);rng1=torch.get_rng_state();torch.set_rng_state(state);out2=enabled(tokens)
    assert torch.equal(out1['actions'][0],out2['actions'][0]) and torch.equal(rng1,torch.get_rng_state())

def test_single_patch_predictor_none_grad_across_adapters():
    from model.runtime.native_variable import NativeVariableRegions
    torch.manual_seed(19);m=model('dense');m.optimize_routes=True
    tokens=torch.randint(0,256,(2,16));actions=torch.zeros(2,2,16,dtype=torch.bool);actions[:,:,-1]=True
    for adapter in (None, NativeVariableRegions(m)):
        m.zero_grad(set_to_none=True)
        result=m(tokens,actions=(actions,),stage_backbone=adapter)
        result['loss'].backward()
        assert result['latent_ntp_pairs'].item()==0
        assert all(p.grad is None for p in m.latent_predictor.parameters())


def test_residual_target_config_factory_and_legacy_default(tmp_path):
    import json
    from experiments.tools.config import normalize_config, load_config
    from experiments.tools.model_factory import models
    base=dict(output='unused',layers_per_scale=[[1,1]],width=8,head_dim=8,
              latent_ntp='dense',pooling='mean',compile=False,fused_regions=False)
    old=normalize_config(base)
    assert old.latent_ntp_target=='next'
    config=normalize_config(dict(base,latent_ntp_target='residual'))
    path=tmp_path/'config.json';path.write_text(json.dumps(vars(config)))
    restored=load_config(path)
    instance=next(iter(models(restored,'cpu').values()))
    assert instance.latent_predictor.target=='residual'
    direct=LatentNTP(8,'dense')
    instance.latent_predictor.load_state_dict(direct.state_dict())
    assert instance.latent_predictor.state_dict().keys()==direct.state_dict().keys()
    with pytest.raises(ValueError,match='target'):
        normalize_config(dict(base,latent_ntp_target='invalid'))
