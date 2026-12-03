"""Opt-in sparse CUDA/sanitizer reproducer."""
import copy
import pytest
import torch
from model.slot_fusion import SlotCrossAttentionFusion,_fourway

@pytest.mark.compile
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA fusion stress')
@pytest.mark.parametrize('length,capacity',[(1,0),(129,128),(511,256)])
def test_flex_sparse_cuda_changed_masks_and_live_backward(length,capacity):
    from experiments.region_graph import capture_region
    from execution.capture import capture_forward
    torch.manual_seed(430)
    actual=SlotCrossAttentionFusion(128,128,heads=4,backend='flex').cuda()
    oracle=copy.deepcopy(actual);oracle.backend='native';oracle.use_compile=False
    fine=torch.randn(2,1,length,256,device='cuda')[...,::2].requires_grad_()
    coarse=torch.randn(2,3,capacity,128,device='cuda',requires_grad=True)
    closed=torch.zeros(2,3,length,device='cuda',dtype=torch.bool)
    if capacity:
        closed[:,:,:min(capacity,length//2)]=True
        closed[1,0]=False;closed[1,1]=False;closed[1,1,-1]=True
        if length==511:
            closed[0,0]=False;closed[0,0,:31]=True;closed[0,0,129:256]=True
    torch.cuda.synchronize()
    replay=capture_region(actual,(fine,coarse,closed))
    reward_static=tuple(x.detach().clone() for x in (fine,coarse,closed))
    reward,unused=capture_forward(actual,reward_static,dtype=torch.bfloat16)
    for shift in (0,37,0):
        closed.copy_(closed.roll(shift,-1))
        for m in (actual,oracle):m.zero_grad(set_to_none=True)
        fine.grad=None;coarse.grad=None
        x=fine.detach().clone().requires_grad_();c=coarse.detach().clone().requires_grad_()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out=replay(fine,coarse,closed);expected=oracle(x,c,closed)
        torch.cuda.synchronize()  # selected forward
        # Replay reward while selected's saved tensors remain live. Its changing
        # segmentation must not overwrite selected forward/backward metadata.
        for a,b in zip(reward_static,(fine.detach()+.1,coarse.detach()-.1,closed.roll(1,-1))):a.copy_(b)
        reward.replay();torch.cuda.synchronize()
        torch.testing.assert_close(out,expected,atol=.04,rtol=.03)
        cotangent=torch.randn_like(out)/out.numel()
        (out*cotangent).sum().backward();torch.cuda.synchronize()
        (expected*cotangent).sum().backward();torch.cuda.synchronize()
        for p,q in [(fine,x),(coarse,c),*zip(actual.parameters(),oracle.parameters())]:
            assert (p.grad is None)==(q.grad is None)
            if p.grad is not None:
                error=(p.grad-q.grad).float().norm();scale=q.grad.float().norm()
                assert error<.04*scale+2e-5,(float(error),float(scale))
        del out,expected,x,c,cotangent
    del replay,reward,unused,reward_static
    torch.cuda.synchronize()
