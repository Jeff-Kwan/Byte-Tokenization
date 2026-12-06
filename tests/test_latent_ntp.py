"""Low-rank next-patch alignment, target detachment and selected-route integration."""
import copy
import pytest
import torch
from torch.nn import functional as F
from model.objective.latent_ntp import LatentNTP, latent_loss
from model.architecture.attention_hierarchy import AttentionHierarchy
from model.architecture.pooling import MeanPool
from experiments.tools.metrics import Metrics
from tests.attention_reference import cpu_attention


def test_formula_target_detach_and_pair_masks():
    torch.manual_seed(41)
    head=LatentNTP(8,bottleneck=3)
    assert head.project[0].out_features==head.project[1].in_features==3
    c=torch.randn(3,5,8,requires_grad=True);z=torch.randn_like(c,requires_grad=True)
    counts=torch.tensor([4,2,0]);stats=head(c,z,counts)
    predictions=head.project(head.norm(c[:,:-1]));target=z.detach()[:,1:]
    expected=torch.cat((F.smooth_l1_loss(predictions[0,:3].float(),target[0,:3],reduction='none').flatten(),
                        F.smooth_l1_loss(predictions[1,:1].float(),target[1,:1],reduction='none').flatten())).mean()
    torch.testing.assert_close(latent_loss(stats),expected)
    assert stats[:,1].tolist()==[3,1,0]
    latent_loss(stats).backward()
    assert z.grad is None and c.grad.abs().sum()>0
    assert c.grad[0,3:].count_nonzero()==0 and c.grad[2].count_nonzero()==0
    assert all(p.grad is not None for p in head.parameters())
    assert latent_loss(head(c.detach(),z.detach(),torch.zeros(3,dtype=torch.long))).item()==0


def model(kind='none',bottleneck=None):
    return cpu_attention(AttentionHierarchy((1,1),dim=8,heads=1,window=8,
        pooling_factory=MeanPool,post_depth=1,latent_ntp=kind,lambda_latent_ntp=.1,
        latent_ntp_bottleneck=bottleneck))


def test_pipeline_rewards_gradients_optimizer_and_checkpoint():
    torch.manual_seed(7);base=model();original=copy.deepcopy(base)
    fast=model('low_rank',bottleneck=3);fast.load_state_dict(base.state_dict(),strict=False)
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
    loaded=model('low_rank',bottleneck=3);loaded.load_state_dict(fast.state_dict())
    metrics=Metrics(None,details=False);metrics.add(b,tokens);got=metrics.summary()
    assert got['latent_ntp_pairs']==4 and got['latent_ntp_loss']==pytest.approx(b['latent_ntp_loss'].item())
    fast.eval()
    assert 'latent_ntp_loss' not in fast(tokens,actions=(actions,))
    # Disabled constructor consumes exactly the same random draws as explicit none.
    torch.manual_seed(8);x=model();r=torch.get_rng_state();torch.manual_seed(8);y=model('none')
    assert torch.equal(r,torch.get_rng_state()) and x.state_dict().keys()==y.state_dict().keys()


def test_selected_latent_pairs_and_empty_capacity():
    m=model('low_rank');tokens=torch.randint(0,256,(2,16));fine=torch.randn(2,1,16,8,requires_grad=True)
    rows=torch.arange(2);masks=torch.zeros(2,16,dtype=torch.bool);masks[:,3::4]=True
    native=m._packed_route_objective(tokens,fine,rows,masks,lambda i,x:m.stages[i](x),False,slots=4,identity_rows=True)
    assert native[2][:,1].tolist()==[3.,3.]
    for n in (0,1):
        masks.zero_()
        if n:masks[:,3]=True
        out=m._packed_route_objective(tokens,fine,rows,masks,lambda i,x:m.stages[i](x),False,slots=n,identity_rows=True)
        assert latent_loss(out[2]).item()==0


def test_native_adapter_joint_result_and_sampling_rng():
    from model.runtime.native_variable import NativeVariableRegions
    torch.manual_seed(12);a=model('low_rank');b=copy.deepcopy(a);b.optimize_routes=True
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
    original=model();enabled=model('low_rank');enabled.load_state_dict(original.state_dict(),strict=False)
    state=torch.get_rng_state();out1=original(tokens);rng1=torch.get_rng_state();torch.set_rng_state(state);out2=enabled(tokens)
    assert torch.equal(out1['actions'][0],out2['actions'][0]) and torch.equal(rng1,torch.get_rng_state())


def test_single_patch_predictor_none_grad_across_adapters():
    from model.runtime.native_variable import NativeVariableRegions
    torch.manual_seed(19);m=model('low_rank');m.optimize_routes=True
    tokens=torch.randint(0,256,(2,16));actions=torch.zeros(2,2,16,dtype=torch.bool);actions[:,:,-1]=True
    for adapter in (None, NativeVariableRegions(m)):
        m.zero_grad(set_to_none=True)
        result=m(tokens,actions=(actions,),stage_backbone=adapter)
        result['loss'].backward()
        assert result['latent_ntp_pairs'].item()==0
        assert all(p.grad is None for p in m.latent_predictor.parameters())


def test_bottleneck_config_factory_and_saved_full_target(tmp_path):
    import json
    from experiments.tools.config import normalize_config,load_config
    from experiments.tools.model_factory import models
    base=dict(output='unused',layers_per_scale=[[1,1]],width=8,head_dim=8,
              latent_ntp='low_rank',pooling='mean',compile=False,fused_regions=False)
    old=normalize_config(dict(base,latent_ntp_target='next',gate_lr_multiplier=.1,
                             tokenizer_lr_multiplier=None,gate_output_weight_decay=10.))
    assert not hasattr(old,'latent_ntp_target')
    assert not {'gate_lr_multiplier','tokenizer_lr_multiplier','gate_output_weight_decay'} & vars(old).keys()
    default=next(iter(models(old,'cpu').values()))
    assert default.latent_predictor.project[0].out_features==4
    assert set(default.latent_predictor.state_dict())=={'norm.weight','project.0.weight','project.1.weight'}
    config=normalize_config(dict(base,latent_ntp_bottleneck=3))
    path=tmp_path/'config.json';path.write_text(json.dumps(vars(config)))
    instance=next(iter(models(load_config(path),'cpu').values()))
    assert instance.latent_predictor.project[0].out_features==3
    instance.latent_predictor.load_state_dict(LatentNTP(8,bottleneck=3).state_dict())
    for rank in (0,-1,8):
        with pytest.raises(ValueError,match='bottleneck'):
            normalize_config(dict(base,latent_ntp_bottleneck=rank))
    for retired in (dict(latent_ntp='dense'),dict(latent_ntp_target='residual')):
        with pytest.raises(ValueError):normalize_config(dict(base,**retired))
    with pytest.raises(ValueError):normalize_config(dict(base,layers_per_scale=[[2]]))
