import argparse
import copy
import types
import pytest
import torch
from model.attention_hierarchy import AttentionHierarchy
from model.scale_integration import FiLMFusion,SkipFusion
from experiments.experiment import models


def test_width_layout_factory_and_empty_coarse_fusion():
    c=argparse.Namespace(layers_per_scale=[[1,2]],width=32,head_dim=16,coarse_width=64,
        post_fine_layers=1,attention_window=512,lambda_byte=1.,lambda_route=1.,
        pooling="projected-residual-attention")
    name,m=next(iter(models(c,torch.device('cpu')).items()))
    assert name=='1-2-widths-32-64'
    assert len(m.stages[0])==1 and len(m.stages[1])==2 and len(m.post)==1
    assert m.stages[0][0].attention.qkv.in_features==32
    assert m.stages[1][0].attention.qkv.in_features==64
    assert m.post[0].attention.qkv.in_features==32
    assert m.pooling[0].value.in_features==32 and m.pooling[0].value.out_features==64
    assert m.pool_norms[0].normalized_shape==(64,)
    assert m.readout.in_features==32
    assert isinstance(m.merge,SkipFusion)
    assert m.merge.project.in_features==96 and m.merge.project.out_features==32
    for fusion in [FiLMFusion(32,64),SkipFusion(32,64)]:
        fine=torch.randn(1,1,8,32,requires_grad=True)
        coarse=torch.empty(1,1,0,64)
        output=fusion(fine,coarse,torch.zeros(1,1,8,dtype=torch.bool))
        assert output.shape==(1,1,8,32)
        output.sum().backward();assert torch.isfinite(fine.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA FlexAttention')
def test_fast_paths_different_widths_and_causality():
    torch.manual_seed(34)
    reference=AttentionHierarchy((1,2),dim=32,coarse_dim=64,heads=2,window=512,
        post_depth=1,emission_gate='linear',lambda_count_advantage=0,
        count_standardized_advantage=False,efficiency_normalization='mean').cuda()
    torch.nn.init.normal_(reference.gates[0].weight,std=.03)
    fast=copy.deepcopy(reference);fast.single_route_ntp=True;fast.deduplicate_routes=True;fast.optimize_routes=True
    tokens=torch.randint(256,(1,128),device='cuda')
    common={};original=fast._routing_objective
    fast._routing_objective=types.MethodType(lambda self,costs,policies:original(common['costs'],policies),fast)
    optimizer=torch.optim.AdamW(fast.parameters(),lr=.001)
    for mode in ['partial','off','on']:
        masks=torch.rand(1,5,128,device='cuda')<.4
        masks[:,2]=masks[:,1]
        if mode=='off':masks.zero_()
        if mode=='on':masks.fill_(True)
        optimizer.zero_grad(set_to_none=True)
        a=reference(tokens,5,actions=(masks,));common['costs']=a['byte_costs'].detach()
        b=fast(tokens,5,actions=(masks,))
        torch.testing.assert_close(a['byte_costs'],b['byte_costs'],atol=3e-6,rtol=3e-5)
        ref_loss=a['byte_costs'][:,0].mean()+a['route_loss']
        ga=torch.autograd.grad(ref_loss,tuple(reference.parameters()),allow_unused=True)
        b['loss'].backward()
        for x,p in zip(ga,fast.parameters()):
            assert (x is None)==(p.grad is None)
            if x is not None:torch.testing.assert_close(x,p.grad,atol=5e-6,rtol=5e-4)
        if mode=='partial':
            optimizer.step()
            assert torch.isfinite(fast.pooling[0].value.weight).all()
            # Restore the matched checkpoint for the next control.
            fast.load_state_dict(reference.state_dict())
    reference.eval();changed=tokens.clone();changed[:,64:]=(changed[:,64:]+31)%256
    mask=torch.ones(1,1,128,device='cuda',dtype=torch.bool)
    with torch.no_grad():
        a=reference(tokens,1,actions=(mask,));b=reference(changed,1,actions=(mask,))
    torch.testing.assert_close(a['logits'][...,:64,:],b['logits'][...,:64,:])


def test_equal_width_defaults_are_unchanged():
    torch.manual_seed(12)
    original=AttentionHierarchy((1,2),dim=64)
    torch.manual_seed(12)
    explicit=AttentionHierarchy((1,2),dim=64,coarse_dim=64)
    assert isinstance(original.merge,FiLMFusion)
    assert original.state_dict().keys()==explicit.state_dict().keys()
    for key,value in original.state_dict().items():torch.testing.assert_close(value,explicit.state_dict()[key],rtol=0,atol=0)
