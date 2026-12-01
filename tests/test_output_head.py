import pytest
import torch
from torch.nn import functional as F
from model.output_head import norm_linear_ce, compiled_norm_linear_ce


@pytest.mark.parametrize('width,vocab', [(32,256),(63,127),(128,256),(256,17)])
def test_output_head_native_gradients_and_optimizer(width,vocab):
    torch.manual_seed(93)
    values=[torch.randn(2,1,7,width,dtype=torch.float64),torch.randn(width,dtype=torch.float64),torch.randn(vocab,width,dtype=torch.float64)]
    left=[x.clone().requires_grad_() for x in values];right=[x.clone().requires_grad_() for x in values]
    targets=torch.randint(vocab,(2,1,7));targets[:,:,-1]=-100
    logits=F.linear(F.rms_norm(left[0],(width,),left[1],1e-5),left[2])
    expected=F.cross_entropy(logits.flatten(0,2).float(),targets.flatten(),reduction='none').reshape_as(targets)
    got=norm_linear_ce(*right,targets)
    torch.testing.assert_close(got,expected)
    expected.square().sum().backward();got.square().sum().backward()
    for a,b in zip(left,right):torch.testing.assert_close(a.grad,b.grad)
    opts=[torch.optim.AdamW(x,lr=.001,weight_decay=.1) for x in (left,right)]
    for opt in opts:opt.step()
    for a,b in zip(left,right):torch.testing.assert_close(a,b)


@pytest.mark.compile
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA')
def test_output_head_compile_replay():
    torch.manual_seed(3)
    for width,vocab in [(32,256),(63,127),(256,256)]:
        x=torch.randn(2,1,129,width,device='cuda',requires_grad=True)
        n=torch.randn(width,device='cuda',requires_grad=True)
        w=torch.randn(vocab,width,device='cuda',requires_grad=True)
        y=torch.randint(vocab,(2,1,129),device='cuda');y[:,:,-1]=-100
        with torch.autocast('cuda',dtype=torch.bfloat16):
            ref=norm_linear_ce(x,n,w,y)
            want=torch.autograd.grad(ref.sum(),(x,n,w))
            got=compiled_norm_linear_ce(x,n,w,y)
            grads=torch.autograd.grad(got.sum(),(x,n,w))
        torch.testing.assert_close(got,ref,atol=.02,rtol=.02)
        for a,b in zip(grads,want):
            assert (a.float()-b.float()).norm()/b.float().norm().clamp_min(1e-8)<.025
        expected_losses=got.detach().clone()
        del ref,got
        def f(a,b,c):return compiled_norm_linear_ce(a,b,c,y)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            graph=torch.cuda.make_graphed_callables(f,(x,n,w))
            z=graph(x,n,w)
            replay_grads=torch.autograd.grad(z.sum(),(x,n,w))
        torch.testing.assert_close(z,expected_losses)
        for a,b in zip(replay_grads,grads):torch.testing.assert_close(a,b)


@pytest.mark.parametrize('kind',['baseline','post-decoder'])
def test_model_final_norm_is_applied_once_in_byte_objective(kind):
    import copy, math
    from model.routed import RoutedByteModel
    from torch import nn
    m=RoutedByteModel();m.scale_pool=None;m.readout=nn.Linear(32,256,bias=False)
    m.out_norm=nn.RMSNorm(32,eps=1e-5) if kind=='baseline' else nn.Identity()
    m.post_norm=nn.RMSNorm(32,eps=1e-5) if kind=='post-decoder' else None
    reference=copy.deepcopy(m)
    a=torch.randn(2,1,7,32,requires_grad=True);b=a.detach().clone().requires_grad_()
    tokens=torch.randint(256,(2,7))
    scores,costs=m._byte_objective([a],tokens)
    norm=reference.post_norm if reference.post_norm is not None else reference.out_norm
    want_scores=reference.readout(norm(b))
    loss=F.cross_entropy(want_scores[:,:,:-1].reshape(-1,256),tokens[:,1:].flatten(),reduction='none').reshape(2,1,6)
    want_costs=F.pad(loss,(1,0),value=math.log(256))
    torch.testing.assert_close(scores,want_scores);torch.testing.assert_close(costs,want_costs)
    costs.sum().backward();want_costs.sum().backward()
    torch.testing.assert_close(a.grad,b.grad)
    for p,q in zip(m.parameters(),reference.parameters()):torch.testing.assert_close(p.grad,q.grad)
