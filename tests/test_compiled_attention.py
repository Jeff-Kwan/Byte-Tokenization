import itertools
import pytest
import torch
from model.runtime.compiled_attention import CompiledAttention
from torch.nn.attention.flex_attention import create_block_mask


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA FlexAttention')
@pytest.mark.slow
def test_execution_contexts_then_singleton_validation_outputs_and_gradients():
    torch.set_num_threads(1);torch.manual_seed(41)
    attention=CompiledAttention()
    limit=torch._dynamo.config.recompile_limit
    contexts=list(itertools.product((16,32),(True,False),(True,False)))
    contexts += [(16,False,True),(32,False,True)]
    for index,(dim,grad,cache) in enumerate(contexts):
        batch=1 if index>=8 else 2
        for length in (128,256):
            packed=torch.randn(batch,length,3,2,dim,device='cuda',dtype=torch.bfloat16,requires_grad=grad)
            q,k,v=[x.transpose(1,2) for x in packed.unbind(2)]
            mask=create_block_mask(lambda b,h,q,k:q>=k,B=None,H=None,Q_LEN=length,KV_LEN=length,device='cuda:0',_compile=True)
            with torch.set_grad_enabled(grad),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=cache):
                out=attention(q,k,v,block_mask=mask)
                ref=torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=True)
            torch.testing.assert_close(out,ref,atol=.02,rtol=.02)
            if grad:
                dy=torch.randn_like(out)
                a=torch.autograd.grad(out,packed,dy)[0]
                b=torch.autograd.grad(ref,packed,dy)[0]
                torch.testing.assert_close(a,b,atol=.04,rtol=.04)
    assert len(attention.variants)==10
    assert torch._dynamo.config.recompile_limit==limit


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA FlexAttention')
@pytest.mark.slow
def test_training_batches_then_validation_and_outer_compile():
    from model.architecture.local_attention import LocalAttention
    module=LocalAttention(32,2,64).cuda()
    for batch in (16,64,1):
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            x=torch.randn(batch,128,32,device='cuda');y=module(x)
            assert torch.isfinite(y).all()
    # Preserve whole-block compile: dispatcher must not create nested compilers.
    module.prepare(128,torch.device('cuda:0'))
    compiled=torch.compile(module,fullgraph=True,dynamic=False)
    x=torch.randn(1,128,32,device='cuda')
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        torch.testing.assert_close(compiled(x),module(x),atol=.02,rtol=.02)
