import torch
import pytest
from model.attention_hierarchy import AttentionHierarchy
from model.routed import routing_loss

@pytest.mark.parametrize('link',['sinh-sigmoid','asinh-sigmoid'])
def test_sinh_policy_probability_loss_penalty_and_gradients(link):
 transform = torch.sinh if link == 'sinh-sigmoid' else torch.asinh
 m=AttentionHierarchy((1,1),dim=8,gate_policy_link=link,count_standardized_advantage=False,efficiency_normalization='mean',lambda_emit=.01,lambda_count_advantage=0.,init_emit_prob=.25)
 torch.testing.assert_close(m.policy_probability(m.gates[0][-1].bias),torch.tensor([.25]))
 z=torch.linspace(-3,3,17).reshape(1,1,17).requires_grad_();a=torch.rand(1,5,17)<.5;c=torch.rand(1,5,17);valid=torch.ones_like(a)
 r=m._result([],None,[(z.expand_as(a),a,valid)],byte_objective=(None,c))
 expected=c.mean()+routing_loss(c,transform(z).expand_as(a),a,valid,routing_decay=m.routing_decay)+.01*transform(z).sigmoid().mean()
 torch.testing.assert_close(r['loss'],expected)
 torch.testing.assert_close(torch.autograd.grad(r['loss'],z,retain_graph=True)[0],torch.autograd.grad(expected,z)[0])
 torch.testing.assert_close(r['probabilities'][0],transform(z.detach()).sigmoid().expand_as(a))
 extreme=torch.tensor([-1000.,1000.],requires_grad=True);m.policy_probability(extreme).sum().backward()
 assert torch.isfinite(extreme.grad).all()


import pytest
@pytest.mark.compile
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA replay')
@pytest.mark.parametrize('link',['sinh-sigmoid','asinh-sigmoid'])
def test_sinh_result_and_sampling_replay(link):
 transform = torch.sinh if link == 'sinh-sigmoid' else torch.asinh
 from experiments.region_graph import ResultGraphs
 from experiments.policy_graph import PolicyLayoutGraphs
 m=AttentionHierarchy((1,1),dim=8,gate_policy_link=link,count_standardized_advantage=False,efficiency_normalization='mean',lambda_emit=.01,lambda_count_advantage=0.).cuda()
 result_graph=ResultGraphs(m);layout=PolicyLayoutGraphs(m)
 z=torch.linspace(-2,2,128,device='cuda').reshape(1,1,128).requires_grad_();valid=torch.ones(1,5,128,dtype=torch.bool,device='cuda');costs=torch.rand(1,5,128,device='cuda');selected=costs[:,:1].clone().requires_grad_()
 try:
  for _ in range(3):
   torch.manual_seed(13);expected=torch.rand_like(z.expand_as(valid))<transform(z.detach()).sigmoid()
   torch.manual_seed(13);policy,*_=layout(z,valid)
   assert torch.equal(policy[1],expected)
   with torch.autocast('cuda',dtype=torch.bfloat16):
    a=m._result([],None,[policy],byte_objective=(None,costs),byte_loss=selected.mean())
    b=result_graph(costs.new_empty(0),selected,costs,[policy],False)
   ga=torch.autograd.grad(a['loss'],z)[0];gb=torch.autograd.grad(b['loss'],z)[0]
   torch.testing.assert_close(ga,gb,atol=1e-6,rtol=1e-4)
  assert result_graph.hits>=1 and layout.hits>=1
 finally:result_graph.clear();layout.clear()
