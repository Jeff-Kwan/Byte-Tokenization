"""Block compilation owns execution; the real modules own every operation."""
import copy
import torch
from torch import nn
from model.attention_hierarchy import AttentionHierarchy
from model.fused_regions import enable_fused_regions


def test_enabling_preserves_parameters_checkpoint_and_module_choices():
    m=AttentionHierarchy((1,),dim=8,heads=1)
    block=m.stages[0][0];block.attention=nn.Linear(8,8)
    before=dict(m.named_parameters());state=copy.deepcopy(m.state_dict())
    enable_fused_regions(m)
    assert block.fused_regions
    assert before.keys()==dict(m.named_parameters()).keys()
    assert all(p is dict(m.named_parameters())[name] for name,p in before.items())
    m.load_state_dict(state,strict=True)


def test_activation_change_never_selects_old_silu_math():
    m=AttentionHierarchy((1,),dim=8,heads=1)
    block=m.stages[0][0];block.attention=nn.Linear(8,8)
    enable_fused_regions(m)
    block.whole_byte_compile=True  # Legacy objects can still carry this flag.
    block.mlp[1]=nn.GELU();block.attention_norm=nn.LayerNorm(8)
    reference=copy.deepcopy(block);reference.fused_regions=False
    enable_fused_regions(m)
    assert 'whole_byte_compile' not in block.__dict__
    assert 'whole_global_compile' not in block.__dict__
    x=torch.randn(2,7,8,requires_grad=True);y=x.detach().clone().requires_grad_()
    actual,expected=block(x),reference(y)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    a=torch.autograd.grad(actual.square().mean(),(x,*block.parameters()))
    b=torch.autograd.grad(expected.square().mean(),(y,*reference.parameters()))
    for left,right in zip(a,b):torch.testing.assert_close(left,right,rtol=0,atol=0)


def test_training_factory_enables_compilation_without_replacing_parameters():
    from types import SimpleNamespace
    from experiments.experiment import models
    c=SimpleNamespace(layers_per_scale=[[1]],width=8,head_dim=8,lambda_byte=1.,lambda_route=1.)
    optimized=models(c,'cpu')['1'];c.fused_regions=False
    plain=models(c,'cpu')['1']
    assert optimized.stages[0][0].fused_regions
    assert not plain.stages[0][0].fused_regions
    assert optimized.state_dict().keys()==plain.state_dict().keys()
