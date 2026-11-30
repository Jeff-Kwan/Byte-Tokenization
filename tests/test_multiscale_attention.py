import copy
import types
import torch
import pytest
from model.multiscale_attention import MultiscaleAttentionHierarchy


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA attention backward")
def test_split_gradients_and_adamw():
    torch.manual_seed(12)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    reference=MultiscaleAttentionHierarchy([1,1,2],dim=32,heads=1,window=4,post_depths=[1,1]).cuda()
    # Nonzero heads ensure the policy trains its upstream representation.
    for gate in reference.gates:torch.nn.init.normal_(gate[-1].weight,std=.1)
    fast=copy.deepcopy(reference);fast.single_route_ntp=True;fast.deduplicate_routes=True
    opts=[torch.optim.AdamW(m.parameters(),lr=.001) for m in (reference,fast)]
    common={}
    original=fast._routing_objective
    fast._routing_objective=types.MethodType(lambda self,costs,policies: original(common["costs"],policies),fast)
    for step in range(3):
        x=torch.randint(256,(2,16),device="cuda");a=torch.rand(2,3,16,device="cuda")<.6;c=(torch.rand(2,3,16,device="cuda")<.5)&a
        a[:,2]=a[:,1];c[:,2]=c[:,1]
        for m,opt in zip((reference,fast),opts):
            opt.zero_grad(set_to_none=True);r=m(x,3,actions=(a,c))
            if m is reference:common['costs']=r['byte_costs'].detach()
            else:torch.testing.assert_close(r['byte_costs'],common['costs'],atol=2e-6,rtol=2e-5)
            loss=r['loss'] if m is fast else r['byte_costs'][:,0].mean()+r['route_loss']
            loss.backward()
        for p,q in zip(reference.parameters(),fast.parameters()):
            assert (p.grad is None)==(q.grad is None)
            if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=2e-6,rtol=2e-4)
        for opt in opts:opt.step()
        for (name,p),q in zip(reference.named_parameters(),fast.parameters()):
            torch.testing.assert_close(p,q,atol=2e-6,rtol=2e-4,msg=lambda message: name+": "+message)
        for p,q in zip(reference.parameters(),fast.parameters()):
            for key in ('exp_avg','exp_avg_sq'):
                if key in opts[0].state[p]:torch.testing.assert_close(opts[0].state[p][key],opts[1].state[q][key],atol=2e-6,rtol=2e-4)
