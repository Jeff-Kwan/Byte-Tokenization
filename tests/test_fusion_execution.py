"""Matched-state own-gradient/AdamW and replay controls for supported fusions."""
import copy
import gc
import json
import pytest
import torch
from model.scale_integration import make_scale_integration
from experiments.experiment import make_optimizer
from experiments.region_graph import capture_region
from execution.capture import capture_forward


@pytest.mark.compile
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA replay')
@pytest.mark.parametrize('kind',['film','co-modulation','slot-flex'])
@pytest.mark.parametrize('width',[128,256])
def test_fusion_variable_shapes_own_optimizer_and_reward_replay(kind,width):
    torch.manual_seed(197)
    fast=make_scale_integration(width,kind,width,heads=4).cuda();fast.use_compile=True
    native=copy.deepcopy(fast);native.use_compile=False
    if kind=='slot-flex':native.backend='native'
    opts=[make_optimizer(m,.0001,weight_decay=.1) for m in (fast,native)]
    generator=torch.Generator(device='cuda').manual_seed(37)
    worst_grad=0.;worst_moment=0.
    def relative(left,right):
        if left.numel()==0:return 0.
        return float((left.float()-right.float()).norm()/right.float().norm().clamp_min(1e-12))
    for length,patches in [(129,32),(257,64),(129,0),(129,32)]:
        x=torch.randn(2,1,length,width,device='cuda',generator=generator,requires_grad=True)
        c=torch.randn(2,2,patches,width,device='cuda',generator=generator,requires_grad=True)
        mask=torch.zeros(2,2,length,device='cuda',dtype=torch.bool)
        if patches:mask[:,:,-patches:]=True
        replay=capture_region(fast,(x,c,mask))
        for shift in (0,1):
            fast.load_state_dict(native.state_dict());opts[0].load_state_dict(copy.deepcopy(opts[1].state_dict()))
            if patches:mask.copy_(mask.roll(shift,-1))
            for opt in opts:opt.zero_grad(set_to_none=True)
            x.grad=None;c.grad=None
            a=x.detach().clone().requires_grad_();b=c.detach().clone().requires_grad_()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                actual=replay(x,c,mask);expected=native(a,b,mask)
            cotangent=torch.randn(actual.shape,device='cuda',generator=generator)/actual.numel()
            (actual*cotangent).sum().backward();(expected*cotangent).sum().backward()
            torch.testing.assert_close(actual,expected,atol=.04,rtol=.03)
            for left,right in [(x.grad,a.grad),(c.grad,b.grad),*[(p.grad,q.grad) for p,q in zip(fast.parameters(),native.parameters())]]:
                assert (left is None)==(right is None)
                if left is not None:
                    error=relative(left,right);worst_grad=max(worst_grad,error)
                    assert error<.04,(kind,width,'gradient relative L2',error)
                    torch.testing.assert_close(left,right,atol=2e-4,rtol=.04)
            for opt in opts:opt.step()
            for p,q in zip(fast.parameters(),native.parameters()):
                torch.testing.assert_close(p,q,atol=2.1e-4,rtol=0)
                for name in ('exp_avg','exp_avg_sq','step'):
                    if name in opts[0].state[p]:
                        left,right=opts[0].state[p][name],opts[1].state[q][name]
                        error=relative(left,right);worst_moment=max(worst_moment,error)
                        assert error<.08,(kind,width,name,'relative L2',error)
                        torch.testing.assert_close(left,right,atol=2e-5,rtol=.04)
            del actual,expected,a,b,cotangent
        del replay
        torch.cuda.synchronize();gc.collect()
        # Reward-only replay uses the same optimized module without autograd.
        static=(x.detach().clone(),c.detach().clone(),mask.clone())
        graph,output=capture_forward(fast,static,dtype=torch.bfloat16)
        for _ in range(2):
            static[0].add_(.01)
            graph.replay()
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):expected=native(*static)
            torch.testing.assert_close(output,expected,atol=.04,rtol=.03)
        del graph,output,expected,static,x,c,mask
        torch.cuda.synchronize();gc.collect()
    print(json.dumps(dict(kind=kind,width=width,worst_gradient_relative_l2=worst_grad,worst_moment_relative_l2=worst_moment)))
    del fast,native,opts
    gc.collect();torch.cuda.empty_cache()
