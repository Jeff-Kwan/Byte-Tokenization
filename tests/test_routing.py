import itertools

import pytest
import torch

from model.objective.routed import Policy, mapped_routing_loss, routing_loss


def test_only_later_byte_costs_credit_each_action():
    # One sequence, three tokenizations. Large unequal first-byte errors must
    # have no effect on any action, and the final action has no future cost.
    costs = torch.tensor([[[99., 3., 2.], [71., 1., 2.], [57., 2., 5.]]],
                         requires_grad=True)
    logits = torch.zeros_like(costs, requires_grad=True)
    actions = torch.tensor([[[True, False, True], [False, True, False], [True, True, False]]])
    routing_loss(costs, logits, actions).backward()

    # Raw suffix sums are [5, 3, 7] and [2, 2, 5]. Subtract each row's
    # peer mean, divide by T, then average the policy gradients across G.
    centered = torch.tensor([[[0., -1.5, 0.], [-3., -1.5, 0.], [3., 3., 0.]]])
    expected = centered * (actions.float() - 0.5) / 9
    torch.testing.assert_close(logits.grad, expected)
    assert costs.grad is None


@pytest.mark.parametrize("decay", [0.0, 0.7, 1.0])
def test_routing_decay_matches_explicit_future_costs(decay):
    costs = torch.arange(14.).square().reshape(1, 2, 7)
    logits = torch.zeros_like(costs, requires_grad=True)
    actions = torch.ones_like(costs, dtype=torch.bool)
    routing_loss(costs, logits, actions, routing_decay=decay).backward()
    expected = torch.zeros_like(costs)
    for t in range(7):
        for u in range(t + 1, 7):
            expected[..., t] += decay**(u-t-1) * (costs[..., u] - costs.flip((1,))[..., u])
    torch.testing.assert_close(logits.grad, expected * 0.5 / (2 * 7))


def test_upper_policy_gathers_future_credit_on_raw_byte_time():
    cost=torch.tensor([[[5.,2.,9.,4.,8.,1.,3.],[5.,7.,1.,3.,5.,8.,2.]]])
    times=torch.tensor([[[0,3,5,6],[1,2,4,6]]])
    eligible=torch.tensor([[[1,1,1,1],[1,1,1,0]]],dtype=torch.bool)
    actions=torch.tensor([[[0,1,1,1],[1,0,1,0]]],dtype=torch.bool)
    logits=torch.tensor([[[.1,-.2,.7,-.3],[.4,.8,-.4,.9]]],requires_grad=True)
    for gamma in (0.,.37,1.):
        expected=logits.new_zeros(())
        for g in range(2):
            for k,t in enumerate(times[0,g].tolist()):
                if not eligible[0,g,k]:continue
                value=sum(gamma**(s-t-1)*(cost[0,g,s]-cost[0,1-g,s]) for s in range(t+1,7))/7
                logpi=torch.nn.functional.logsigmoid(logits[0,g,k] if actions[0,g,k] else -logits[0,g,k])
                expected=expected+value*logpi/2
        actual=mapped_routing_loss(cost,Policy(logits,actions,eligible,times),routing_decay=gamma)
        torch.testing.assert_close(actual,expected)
        torch.testing.assert_close(torch.autograd.grad(actual,logits,retain_graph=True)[0],torch.autograd.grad(expected,logits,retain_graph=True)[0])
    # Upper final token is NOT the final raw byte; it retains future credit.
    grad=torch.autograd.grad(mapped_routing_loss(cost,Policy(logits,actions,eligible,times),routing_decay=1.),logits)[0]
    assert grad[0,0,2]!=0 and grad[0,0,3]==0
    full=torch.zeros(1,2,7,dtype=torch.bool)
    full[:,:,::2]=True
    full_logits=torch.randn(1,2,7,requires_grad=True)
    all_valid=torch.ones_like(full)
    byte_times=torch.arange(7).expand(1,2,7)
    torch.testing.assert_close(routing_loss(cost,full_logits,full,all_valid,routing_decay=.37),mapped_routing_loss(cost,Policy(full_logits,full,all_valid,byte_times),routing_decay=.37))
    identical=cost[:,:1].expand_as(cost)
    assert mapped_routing_loss(identical,Policy(logits,actions,eligible,times),routing_decay=.37).item()==0


def test_paired_joint_policy_gradient_keeps_reward_middle_differentiable():
    theta=torch.tensor(-.4,requires_grad=True);phi=torch.tensor(.3,requires_grad=True);eta=torch.tensor(.2,requires_grad=True)
    params=(theta,phi,eta)
    outcomes=[(0,0),(1,0),(1,1)]
    p=theta.sigmoid();q=(eta+1.2*phi).sigmoid()
    probs=[1-p,p*(1-q),p*q]
    def cost(a,b):
        return torch.stack((phi.new_tensor(0.),(.4+.2*a*phi).square(),(1.3+phi*(.3+a)+.7*a*b).square()))
    exact=sum(prob*cost(a,b).mean() for prob,(a,b) in zip(probs,outcomes))
    expected=torch.autograd.grad(exact,params,retain_graph=True)
    estimate=[torch.zeros_like(x) for x in params]
    detached_estimate=[torch.zeros_like(x) for x in params]
    for (i,(a,b)),(j,(aa,bb)) in itertools.product(enumerate(outcomes),repeat=2):
        weight=(probs[i]*probs[j]).detach()
        costs=torch.stack((cost(a,b),cost(aa,bb)))[None]
        lower_logits=theta.expand(1,2,3)
        lower_actions=torch.tensor([[[a,0,0],[aa,0,0]]],dtype=torch.bool)
        lower_eligible=torch.tensor([[[1,0,0],[1,0,0]]],dtype=torch.bool)
        upper_eligible=torch.tensor([[[a],[aa]]],dtype=torch.bool)
        upper_actions=torch.tensor([[[b],[bb]]],dtype=torch.bool)
        # Shared middle/pool parameter phi participates in all route upper logits.
        upper_logits=torch.stack((eta+phi*(1+.2*a),eta+phi*(1+.2*aa))).reshape(1,2,1)
        upper=Policy(upper_logits,upper_actions,upper_eligible,torch.zeros(1,2,1,dtype=torch.long))
        score0=routing_loss(costs,lower_logits,lower_actions,lower_eligible)
        score1=mapped_routing_loss(costs,upper)
        loss=costs[:,0].mean()+score0+score1
        gradient=torch.autograd.grad(loss,params,retain_graph=True)
        for k,g in enumerate(gradient):estimate[k]+=weight*g
        # A detached reward-route middle/pool state must fail the exact oracle.
        detached_logits=torch.stack((eta+phi*(1+.2*a),eta+phi.detach()*(1+.2*aa))).reshape(1,2,1)
        bad=costs[:,0].mean()+score0+mapped_routing_loss(costs,Policy(detached_logits,upper_actions,upper_eligible,upper.byte_times))
        gradient=torch.autograd.grad(bad,params,retain_graph=True)
        for k,g in enumerate(gradient):detached_estimate[k]+=weight*g
    for a,b in zip(estimate,expected):torch.testing.assert_close(a,b)
    assert abs(detached_estimate[1]-expected[1])>1e-3
