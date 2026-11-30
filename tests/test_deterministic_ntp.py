import torch
from model.routed import sample_emission_actions
from model.attention_hierarchy import AttentionHierarchy


def test_deterministic_reference_independent_rl_and_exclusion():
    p=torch.tensor([[[.1,.5,.9]]]).expand(2,5,3)
    u=torch.rand(2,5,3)
    a=sample_emission_actions(p,u,deterministic_reference=True)
    assert torch.equal(a[:,:1],p[:,:1]>=.5)
    assert torch.equal(a[:,1:],u[:,1:]<p[:,1:])
    m=AttentionHierarchy((1,1),dim=32,heads=2,emission_gate="linear",deterministic_ntp_route=True,route_exclude_reference=True)
    z=torch.randn(2,5,8,requires_grad=True);actions=torch.rand(2,5,8)<.5;valid=torch.ones_like(actions);cost=torch.rand(2,5,8)
    policy=(z,actions,valid)
    ref=m._routing_objective(cost,[policy]);changed=cost.clone();changed[:,0]+=100
    torch.testing.assert_close(ref,m._routing_objective(changed,[policy]))
    grad=torch.autograd.grad(ref,z)[0];assert not grad[:,0].any()


@__import__('pytest').mark.skipif(not torch.cuda.is_available(),reason='CUDA replay')
def test_deterministic_reference_policy_replay_preserves_independent_draws():
    from experiments.policy_graph import PolicyLayoutGraphs
    m=AttentionHierarchy((1,1),dim=32,heads=2,emission_gate='linear',deterministic_ntp_route=True,route_exclude_reference=True).cuda()
    rt=PolicyLayoutGraphs(m)
    z=torch.randn(2,1,128,device='cuda',requires_grad=True)
    valid=torch.ones(2,5,128,device='cuda',dtype=torch.bool)
    for _ in range(5):
        torch.manual_seed(202)
        u=torch.rand_like(z.float().expand_as(valid))
        expected=sample_emission_actions(z.float().expand_as(valid).sigmoid(),u,deterministic_reference=True)
        torch.manual_seed(202)
        with torch.autocast('cuda',dtype=torch.bfloat16):policy,*_=rt(z,valid)
        assert torch.equal(policy[1],expected)
    assert rt.hits>0


def test_random_weights_keep_requested_initial_bias():
    import argparse,json,math
    from experiments.experiment import models
    c=argparse.Namespace(**json.load(open('configs/pg19-hierarchy-det-ntp.json')))
    torch.manual_seed(c.seed)
    _,m=next(iter(models(c,torch.device('cpu')).items()))
    assert m.gates[0].weight.count_nonzero()>0
    torch.testing.assert_close(m.gates[0].bias,torch.full_like(m.gates[0].bias,math.log(.25/.75)))
