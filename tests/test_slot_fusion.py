import copy
import pytest
import torch
from model.slot_fusion import SlotCrossAttentionFusion,_fourway


def test_fourway_matches_sdpa():
    torch.manual_seed(1);q=torch.randn(2,2,8,4);k=torch.randn(2,2,12,4);v=torch.randn_like(k);patch=torch.randint(0,3,(2,8))
    out=_fourway(q,k,v,patch)
    expected=torch.empty_like(out)
    for b in range(2):
        for t in range(8):
            idx=int(patch[b,t])*4
            expected[b,:,t]=torch.nn.functional.scaled_dot_product_attention(q[b,:,t:t+1],k[b,:,idx:idx+4],v[b,:,idx:idx+4])[:,0]
    torch.testing.assert_close(out,expected)


def test_causal_alignment_empty_and_ablation():
    torch.manual_seed(2);m=SlotCrossAttentionFusion(32,64,backend='native')
    x=torch.randn(2,1,16,32);c=torch.randn(2,1,2,64);mask=torch.zeros(2,1,16,dtype=torch.bool);mask[:,:,4]=True;mask[:,:,10]=True
    y=m(x,c,mask);changed=c.clone();changed[:,:,1]+=20
    torch.testing.assert_close(y[:,:,:10],m(x,changed,mask)[:,:,:10])
    torch.testing.assert_close(y[:,:,:4],m.skip_norm(x)[:,:,:4])
    torch.testing.assert_close(m(x,c[:,:,:0],torch.zeros_like(mask)),m.skip_norm(x))
    torch.testing.assert_close(m(x,c,mask,True),m.skip_norm(x))


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA attention')
@pytest.mark.parametrize('backend',['flex','direct'])
def test_cuda_backends_gradients(backend):
    torch.manual_seed(3);m=SlotCrossAttentionFusion(32,64,heads=1 if backend=='direct' else 2,backend='compiled' if backend=='direct' else backend,direct=backend=='direct').cuda();ref=copy.deepcopy(m);ref.backend='native'
    for length,n in [(128,32),(256,64),(128,1)]:
        x=torch.randn(2,1,length,32,device='cuda');c=torch.randn(2,1,n,64,device='cuda');mask=torch.zeros(2,1,length,dtype=torch.bool,device='cuda');mask[:,:,-n:]=True
        grads=[];ys=[]
        for model in (m,ref):
            model.zero_grad(set_to_none=True);a=x.clone().requires_grad_();b=c.clone().requires_grad_()
            with torch.autocast('cuda',dtype=torch.bfloat16):y=model(a,b,mask)
            y.float().square().mean().backward();ys.append(y.detach());grads.append((a.grad,b.grad))
        torch.testing.assert_close(*ys,atol=.02,rtol=.02)
        for a,b in zip(*grads):torch.testing.assert_close(a,b,atol=.0003,rtol=.03)
        for a,b in zip(m.parameters(),ref.parameters()):torch.testing.assert_close(a.grad,b.grad,atol=.003,rtol=.03)


def test_direct_single_head_is_four_dot_products_and_weighted_sum():
    torch.manual_seed(4);m=SlotCrossAttentionFusion(32,64,heads=1,backend='native',direct=True)
    fine=torch.randn(1,1,8,32);coarse=torch.randn(1,1,1,64);mask=torch.zeros(1,1,8,dtype=torch.bool);mask[:,:,2]=True
    q=m.skip_norm(fine);kv=m.key_value(m.coarse_norm(coarse)).reshape(4,2,32);k,v=kv[:,0],kv[:,1]
    w=(q[0,0,2:]@k.T/(32**.5)).softmax(-1)
    expected=q.clone();expected[0,0,2:]+=w@v
    torch.testing.assert_close(m(fine,coarse,mask),expected)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA replay')
@pytest.mark.parametrize('backend',['flex'])
def test_replay_handles_changing_boundaries_at_fixed_capacity(backend):
    from experiments.region_graph import capture_region
    torch.manual_seed(5);m=SlotCrossAttentionFusion(32,64,backend=backend).cuda();ref=copy.deepcopy(m);ref.backend='native'
    x=torch.randn(2,1,128,32,device='cuda',requires_grad=True);c=torch.randn(2,1,128,64,device='cuda',requires_grad=True);mask=torch.zeros(2,1,128,device='cuda',dtype=torch.bool)
    replay=capture_region(m,(x,c,mask))
    for rate in (0.,.2,1.,.5):
        mask.copy_(torch.rand_like(mask,dtype=torch.float32)<rate)
        for model in (m,ref):model.zero_grad(set_to_none=True)
        x.grad=None;c.grad=None
        with torch.autocast('cuda',dtype=torch.bfloat16):actual=replay(x,c,mask)
        actual.float().square().mean().backward()
        gx=x.grad.clone();gc=c.grad.clone();a=x.detach().clone().requires_grad_();b=c.detach().clone().requires_grad_()
        with torch.autocast('cuda',dtype=torch.bfloat16):expected=ref(a,b,mask)
        expected.float().square().mean().backward()
        torch.testing.assert_close(actual,expected,atol=.02,rtol=.02)
        torch.testing.assert_close(gx,a.grad,atol=.0003,rtol=.03)
        torch.testing.assert_close(gc,b.grad,atol=.0003,rtol=.03)
