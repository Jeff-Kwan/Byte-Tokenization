import numpy as np
import torch
from experiments.checkpoint_study import comparison,mixed_state,intervention_masks,pressure_by_stratum,select_intervention_base
from experiments.analyze_checkpoint_bump import unique


def test_exact_route_comparison_and_multiplicity():
    masks=np.zeros((8,9),dtype=bool);masks[1,-1]=True
    assert unique(masks)==2
    assert unique(masks[:1].repeat(8,axis=0))==1


def test_mixed_state_partition_and_diagonal():
    a={k:torch.tensor(1.) for k in ['embedding.weight','stages.0.x','pooling.0.x','pool_norms.0.x','gates.0.x','stages.1.x','merge.x','readout.weight']}
    b={k:torch.tensor(2.) for k in a}
    m=mixed_state(a,b)
    assert m['gates.0.x']==1 and m['merge.x']==2 and m['pool_norms.0.x']==1
    assert all(torch.equal(v,a[k]) for k,v in mixed_state(a,a).items())


def test_flip_changes_only_intervention_and_preserves_prefix():
    base=torch.tensor([True,False,False,True,False])
    pair=intervention_masks(base,2)
    assert torch.equal(pair[0,:2],pair[1,:2])
    assert torch.equal(pair[0,3:],pair[1,3:])
    assert int((pair[0]!=pair[1]).sum())==1
    assert pair[0,2] and not pair[1,2]
    assert not base[2]


def test_gradient_decomposition_reconstruction_and_zero_reference():
    x=torch.tensor([1.,2.],requires_grad=True)
    predictive=torch.autograd.grad((x*x).sum(),x)[0]
    modulated=torch.autograd.grad((x*x*torch.tensor([2.,.5])).sum(),x)[0]
    correction=modulated-predictive
    assert comparison(predictive+correction,modulated)['difference_norm']==0
    assert comparison(torch.ones(2),torch.zeros(2))['relative_l2'] is None


def test_output_bias_pressure_matches_routing_autograd():
    from model.routed import routing_loss
    bias=torch.tensor(.2,requires_grad=True)
    logits=bias.expand(2,8,9)
    costs=torch.arange(144,dtype=torch.float32).reshape(2,8,9)/100
    actions=(torch.arange(144).reshape(2,8,9)%3)==0
    loss=routing_loss(costs,logits,actions,routing_decay=.999,count_standardized_advantage=True,
                      efficiency_temperature=8.,efficiency_normalization='sign-mass')
    grad=torch.autograd.grad(loss,bias)[0]
    report=pressure_by_stratum(costs,logits,actions,{})
    torch.testing.assert_close(grad,torch.tensor(-report['all']['modulated_ascent']),atol=1e-7,rtol=1e-5)


def test_stochastic_intervention_selects_one_original_route():
    masks=dict(sampled=np.zeros((3,2,8,9),dtype=bool),threshold=np.ones((2,9),dtype=bool))
    masks['sampled'][1,1,0,4]=True
    base=select_intervention_base(masks,'sampled',1,1)
    assert base.shape==(9,) and base.sum()==1 and base[4]
    assert select_intervention_base(masks,'threshold',0,1).all()
    assert intervention_masks(torch.from_numpy(base),2).shape==(2,9)


def test_sign_mass_is_neutral_for_two_identical_route_classes():
    actions=torch.zeros(1,8,9,dtype=torch.bool);actions[:,3:]=True
    costs=torch.zeros(1,8,9);costs[:,3:]=1.
    logits=torch.full((1,8,9),.2)
    report=pressure_by_stratum(costs,logits,actions,{})
    assert abs(report['all']['modulation_change'])<1e-8
