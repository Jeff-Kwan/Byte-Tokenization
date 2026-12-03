"""Focused authoritative-forward and compiled replay controls; no compile matrix."""
import copy
import pytest
import torch
from torch import nn
from model.architecture.attention_hierarchy import LocalAttentionBlock
from cuda_runtime.compile import CompiledMethod


@pytest.mark.extended
@pytest.mark.compile
def test_compiler_traces_changed_activation_and_norm():
    torch.manual_seed(127)
    fast=LocalAttentionBlock(8,1);fast.attention=nn.Linear(8,8,bias=True)
    native=copy.deepcopy(fast)
    compiler=CompiledMethod('_forward',backend='eager')
    for length,change in ((7,False),(11,True),(7,False)):
        if change:
            fast.mlp[1]=nn.GELU();native.mlp[1]=nn.GELU()
            fast.attention_norm=nn.LayerNorm(8,eps=.03)
            native.attention_norm=copy.deepcopy(fast.attention_norm)
            fast.mlp[0]=nn.Linear(8,32,bias=True)
            native.mlp[0]=copy.deepcopy(fast.mlp[0])
        x=torch.randn(2,length,8,requires_grad=True);z=x.detach().clone().requires_grad_()
        a,b=compiler(fast,x),native(z)
        torch.testing.assert_close(a,b)
        left=torch.autograd.grad(a.square().mean(),(x,*fast.parameters()))
        right=torch.autograd.grad(b.square().mean(),(z,*native.parameters()))
        for p,q in zip(left,right):torch.testing.assert_close(p,q)


@pytest.mark.extended
@pytest.mark.compile
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA compiled replay')
def test_actual_block_public_flash_replay_reuse_and_shape():
    from model.architecture.global_attention import GlobalAttention
    from model.runtime.region_graph import capture_region,attention_resources
    torch.manual_seed(127)
    native=LocalAttentionBlock(32,2).cuda()
    native.attention=GlobalAttention(32,2,'rope',backend='flash').cuda()
    native.fused_regions=False
    native.attention.use_compile=False
    fast=copy.deepcopy(native)
    # Production whole-block compilation must run inside capture warmup. Keep
    # the reference eager; do not substitute the test-only eager compiler.
    fast.fused_regions=True
    owners={}
    compiler=None
    try:
        for length in (8,8,12,8):
            x=torch.randn(2,length,32,device='cuda',requires_grad=True)
            y=x.detach().clone().requires_grad_()
            if length not in owners:
                attention_resources([fast],length,x.device)
                owners[length]=capture_region(fast,(y,))
                assert isinstance(fast._compiled_forward,CompiledMethod)
                assert fast._compiled_forward.backend is None  # native Inductor
                assert fast._compiled_forward.variants  # actually invoked
                if compiler is None:compiler=fast._compiled_forward
                else:assert fast._compiled_forward is compiler
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                a,b=native(x),owners[length](y)
            torch.testing.assert_close(a,b,atol=.002,rtol=.002)
            left=torch.autograd.grad(a.square().mean(),(x,*native.parameters()))
            right=torch.autograd.grad(b.square().mean(),(y,*fast.parameters()))
            for p,q in zip(left,right):
                torch.testing.assert_close(p,q,atol=2e-5,rtol=.01)
        assert set(owners)=={8,12}
        assert not getattr(native,'_compiled_forward',None)
    finally:
        torch.cuda.synchronize();owners.clear()
