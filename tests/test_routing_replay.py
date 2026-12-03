"""One native joint objective serves ordinary and managed result regions."""
import copy

import pytest
import torch

from model.runtime.region_graph import ResultGraphs,ResultRegion
from model.objective.routed import RoutedByteModel


def objective_model():
    model=RoutedByteModel()
    model.lambda_byte=model.lambda_route=1.
    model.lambda_emit=.1
    model.lambda_gate_confidence=.1
    model.gate_confidence_bound=4.
    model.routing_decay=.999
    return model.train()


@pytest.mark.parametrize('active',[None,[True,True],[True,False],[False,False]])
@pytest.mark.parametrize('skip_routing',[False,True])
def test_routing_replay_matches_gate_gradients_and_adamw(active,skip_routing):
    torch.manual_seed(92)
    model=objective_model();managed=ResultGraphs(model)
    selected=torch.nn.Parameter(torch.rand(2,1,8)+1.)
    logits=torch.nn.Parameter(torch.randn(2,1,8)*5.)
    other=[torch.nn.Parameter(x.detach().clone()) for x in (selected,logits)]
    opts=[torch.optim.AdamW(parameters,lr=.001,weight_decay=.1)
          for parameters in ((selected,logits),other)]
    actions=torch.rand(2,3,8)<.25
    eligibility=torch.ones(2,1,8,dtype=torch.bool).expand_as(actions)
    costs=torch.rand(2,3,8)+1.
    active=None if active is None else torch.tensor(active)
    all_rejected=active is not None and not bool(active.any())
    outputs=[]
    for replay,(s,z),opt in zip((False,True),((selected,logits),other),opts):
        opt.zero_grad(set_to_none=True)
        # Full-batch denominator and original policies remain intact. An empty
        # predictor must leave its parameters unused, rather than zero-gradient.
        values=(torch.zeros_like(s) if all_rejected else s if active is None else s*active[:,None,None])
        rewards=costs.clone().requires_grad_()
        policy=(z.expand_as(actions),actions,eligibility)
        if replay:
            out=managed(torch.empty(2,1,8,256),values,rewards,[policy],skip_routing,
                        prediction_active=active)
        else:
            out=model._result([],None,[policy],byte_objective=(None,rewards.detach()),
                              byte_loss=values.mean(),skip_routing=skip_routing,prediction_active=active)
        out['loss'].backward()
        assert rewards.grad is None
        assert (s.grad is None)==all_rejected
        assert z.grad is not None
        outputs.append(out)
    torch.testing.assert_close(outputs[0]['loss'],outputs[1]['loss'])
    torch.testing.assert_close(outputs[0]['route_loss'],outputs[1]['route_loss'])
    for a,b in zip((selected,logits),other):
        assert (a.grad is None)==(b.grad is None)
        if a.grad is not None:torch.testing.assert_close(a.grad,b.grad)
    for opt in opts:opt.step()  # Each optimizer uses its own computed gradients.
    for a,b in zip((selected,logits),other):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        assert (a in opts[0].state)==(b in opts[1].state)
        if a in opts[0].state:
            for key in ('step','exp_avg','exp_avg_sq'):
                torch.testing.assert_close(opts[0].state[a][key],opts[1].state[b][key],rtol=0,atol=0)


@pytest.mark.extended
@pytest.mark.compile
def test_masked_result_traces_authoritative_objective_with_eager_backend():
    model=objective_model()
    native=ResultRegion(model,((True,True),),False,has_prediction_active=True)
    traced=torch.compile(copy.deepcopy(native),backend='eager',fullgraph=True)
    selected=torch.rand(2,1,8,requires_grad=True)
    rewards=torch.rand(2,3,8)
    active=torch.tensor([True,False])
    logits=torch.randn(2,1,8,requires_grad=True)
    actions=torch.rand(2,3,8)<.4
    eligible=torch.ones(2,1,8,dtype=torch.bool)
    values=(selected,rewards,active,logits,actions,eligible)
    expected=native(*values);actual=traced(*values)
    torch.testing.assert_close(actual,expected)
    a=torch.autograd.grad(actual,(selected,logits))
    b=torch.autograd.grad(expected,(selected,logits))
    for x,y in zip(a,b):torch.testing.assert_close(x,y)
