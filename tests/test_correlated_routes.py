import pytest
import torch
from model.routed import sample_emission_actions
from model.attention_hierarchy import AttentionHierarchy

@pytest.mark.parametrize('eps',[0.,.01,1.])
def test_flip_sampler_exact_and_statistics(eps):
    torch.manual_seed(77)
    samples=torch.rand(2,5,10000);p=torch.full_like(samples,.25)
    masks=sample_emission_actions(p,samples,eps)
    base=samples[:,:1]<.25
    assert torch.equal(masks[:,:1],base)
    assert torch.equal(masks[:,1:] ^ base,samples[:,1:]<eps)
    assert abs(float((masks[:,1:] ^ base).float().mean())-eps)<.003
    assert torch.equal(sample_emission_actions(p,samples),samples<p)


def test_sampler_validation():
    for eps in [-.1,1.1,float('nan')]:
        with pytest.raises(ValueError):AttentionHierarchy((1,1),rl_objective='action-value',route_flip_probability=eps)
    with pytest.raises(ValueError):AttentionHierarchy((1,1),route_exclude_reference=True)


def test_reference_exclusion_matches_explicit_four_route_target():
    from model.routed import action_value_loss
    m=AttentionHierarchy((1,1),dim=8,rl_objective='action-value',route_flip_probability=.01,value_exclude_reference=True)
    u=torch.randn(2,1,9,requires_grad=True);costs=torch.rand(2,5,9)
    a=torch.rand(2,5,9)<.5;valid=torch.ones_like(a)
    actual=m._routing_objective(costs,[(u.expand_as(costs),a,valid)])
    expected=action_value_loss(costs[:,1:],u[:,0],a[:,1:],valid[:,1:],routing_decay=m.routing_decay)
    torch.testing.assert_close(actual,expected)
    torch.testing.assert_close(torch.autograd.grad(actual,u,retain_graph=True)[0],torch.autograd.grad(expected,u)[0])


@pytest.mark.parametrize('efficiency', [False, True])
def test_correlated_reinforce_exclusion_loss_gradients_and_optimizer(efficiency):
    from model.routed import routing_loss
    torch.manual_seed(91)
    m=AttentionHierarchy((1,1),dim=8,route_flip_probability=.01,route_exclude_reference=True,
        count_standardized_advantage=efficiency,efficiency_normalization='sign-mass' if efficiency else 'mean',
        efficiency_temperature=4.,lambda_count_advantage=0.)
    initial=torch.randn(2,1,17)
    p,q=[torch.nn.Parameter(initial.clone()) for _ in range(2)]
    opts=[torch.optim.AdamW([x],lr=.001) for x in [p,q]]
    costs=torch.rand(2,5,17);a=torch.rand(2,5,17)<.5;valid=torch.ones_like(a)
    for masks in [a,a[:,:1].expand_as(a),a]:
        for x,opt in zip([p,q],opts):opt.zero_grad(set_to_none=True)
        actual=m._routing_objective(costs,[(p.expand_as(costs),masks,valid)])
        expected=routing_loss(costs[:,1:],q.expand_as(costs)[:,1:],masks[:,1:],valid[:,1:],
            routing_decay=m.routing_decay,count_standardized_advantage=efficiency,
            efficiency_temperature=4.,efficiency_normalization=m.efficiency_normalization)
        actual.backward();expected.backward()
        torch.testing.assert_close(actual,expected);torch.testing.assert_close(p.grad,q.grad)
        for opt in opts:opt.step()
        torch.testing.assert_close(p,q)
        for key in ['exp_avg','exp_avg_sq']:
            torch.testing.assert_close(opts[0].state[p][key],opts[1].state[q][key])


@pytest.mark.compile
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA result replay')
@pytest.mark.parametrize('efficiency',[False,True])
def test_correlated_reinforce_result_replay(efficiency):
    from experiments.region_graph import ResultGraphs
    m=AttentionHierarchy((1,1),dim=8,route_flip_probability=.01,route_exclude_reference=True,
        count_standardized_advantage=efficiency,efficiency_normalization='sign-mass' if efficiency else 'mean',
        efficiency_temperature=4.,lambda_count_advantage=0.).cuda()
    graphs=ResultGraphs(m);torch.manual_seed(712)
    initial=torch.randn(2,1,137,device='cuda')
    ps=[torch.nn.Parameter(initial.clone()) for _ in range(2)]
    opts=[torch.optim.AdamW([p],lr=.001) for p in ps]
    costs=torch.rand(2,5,137,device='cuda');selected=costs[:,:1].clone().requires_grad_()
    a=torch.rand(2,5,137,device='cuda')<.5;valid=torch.ones_like(a)
    try:
        for _ in range(4):
            results=[]
            for i,(p,opt) in enumerate(zip(ps,opts)):
                opt.zero_grad(set_to_none=True);policies=[(p.expand_as(a),a,valid)]
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    r=(m._result([],None,policies,byte_objective=(None,costs),byte_loss=selected.mean()) if i==0
                       else graphs(costs.new_empty(0),selected,costs,policies,False))
                r['loss'].backward();results.append(r)
            torch.testing.assert_close(results[0]['loss'],results[1]['loss'])
            torch.testing.assert_close(ps[0].grad,ps[1].grad,atol=1e-7,rtol=1e-5)
            for opt in opts:opt.step()
            torch.testing.assert_close(*ps,atol=1e-7,rtol=1e-5)
            for key in ['exp_avg','exp_avg_sq']:
                torch.testing.assert_close(opts[0].state[ps[0]][key],opts[1].state[ps[1]][key],atol=1e-7,rtol=1e-5)
        assert graphs.hits>=2
    finally:graphs.clear()
