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


def test_flex_preparation_matches_native_projections_and_sparse_ranges():
    from model.slot_fusion import _slot_prepare
    torch.manual_seed(29)
    m=SlotCrossAttentionFusion(16,24,heads=2,backend='native')
    for t,n in ((129,32),(257,64),(129,0)):
        x=torch.randn(2,1,t,16);c=torch.randn(2,3,n,24)
        mask=torch.zeros(2,3,t,dtype=torch.bool)
        if n:mask[:,:,-n:]=True
        fine,q,k,v,patch,count,index=_slot_prepare(x,c,mask.unsqueeze(-1),m.skip_norm.weight,
            m.coarse_norm.weight,m.slot_norm.weight,m.memory.weight,m.query.weight,
            m.key_value.weight,m.heads,m.skip_norm.eps)
        torch.testing.assert_close(fine,m.skip_norm(x).expand_as(fine))
        expected=m.query(fine).reshape(6,t,2,8).transpose(1,2)
        torch.testing.assert_close(q,expected)
        slots=m.slot_norm(m.memory(m.coarse_norm(c)).unflatten(-1,(4,16)))
        kv=m.key_value(slots).unflatten(-1,(2,2,8))
        for actual,ref in zip((k,v),kv.unbind(-3)):
            ref=torch.nn.functional.pad(ref.reshape(6,-1,2,8).transpose(1,2),(0,0,4,0))
            torch.testing.assert_close(actual,ref)
        torch.testing.assert_close(patch[:,:,0],mask.reshape(6,t).long().cumsum(-1))
        for batch in range(6):
            for tile in range((t+127)//128):
                needed=set((patch[batch,tile*128:min(t,(tile+1)*128),0]*4//128).tolist())
                needed.update(((patch[batch,tile*128:min(t,(tile+1)*128),0]*4+3)//128).tolist())
                served=set(index[batch,0,tile,:count[batch,0,tile]].tolist())
                assert needed <= served


@pytest.mark.parametrize('scales',[2,3])
@pytest.mark.parametrize('heads',[2,4])
def test_fusion_factory_inherits_each_fine_decoder_heads(scales,heads):
    import argparse
    from experiments.experiment import models
    c=argparse.Namespace(layers_per_scale=[[1]*scales],width=16,head_dim=16//heads,
        scale_widths=[16,32,64][:scales],scale_integration='slot-flex',
        lambda_byte=1.,lambda_route=1.,compile=False,fused_regions=False,
        pooling='projected-residual-attention',post_fine_layers=1)
    m=next(iter(models(c,'cpu').values()))
    assert m.merge.heads==m.post[0].attention.heads==heads
    if scales==3:assert m.middle_merge.heads==m.middle_post[0].attention.heads==heads


def test_standalone_direct_flex_keeps_its_native_projection_path():
    m=SlotCrossAttentionFusion(16,24,heads=1,backend='flex',direct=True)
    ref=copy.deepcopy(m);ref.backend='native'
    x=torch.randn(1,1,16,16);c=torch.randn(1,1,2,24)
    closed=torch.zeros(1,1,16,dtype=torch.bool);closed[...,3]=True;closed[...,9]=True
    m.attention=lambda q,k,v,**kwargs:_fourway(q,k,v,closed.reshape(1,16).long().cumsum(-1))
    torch.testing.assert_close(m(x,c,closed),ref(x,c,closed))
