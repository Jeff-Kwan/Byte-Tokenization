import pytest
import torch
from model.fused_regions import _CompiledRegion,_norm


def test_semantic_cache_excludes_sequence_lengths(monkeypatch):
    functions=[]
    def compile(function,**kwargs):functions.append(function);return function
    monkeypatch.setattr(torch,'compile',compile)
    region=_CompiledRegion(_norm)
    weight=torch.nn.Parameter(torch.ones(32))
    for length in [16,33,64,129,257,513,1024,2048,4096]:
        x=torch.randn(2,length,32,requires_grad=True)
        torch.testing.assert_close(region(x,weight,(32,),1e-5),torch.nn.functional.rms_norm(x,(32,),weight,1e-5))
    assert len(region.variants)==1
    for width in [32,64]:
        for grad in [False,True]:
            for cache in [False,True]:
                with torch.set_grad_enabled(grad),torch.autocast('cuda',enabled=False,cache_enabled=cache):
                    x=torch.randn(2,16,width,requires_grad=grad)
                    region(x,torch.ones(width,requires_grad=grad),(width,),1e-5)
    assert len({id(fn.__code__) for fn in functions})==len(functions)
    assert len({fn.__code__.co_name for fn in functions})==len(functions)


@pytest.mark.compile
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA compiled RMSNorm')
def test_compiled_norm_many_contexts_and_dynamic_lengths():
    region=_CompiledRegion(_norm)
    limit=torch._dynamo.config.recompile_limit
    for width in [32,64]:
        for dtype in [torch.float32,torch.bfloat16]:
            for grad in [False,True]:
                for cache in [False,True]:
                    weight=torch.nn.Parameter(torch.ones(width,device='cuda'))
                    for length in [128,256,512]:
                        x=torch.randn(2,length,width,device='cuda',dtype=dtype,requires_grad=grad)
                        with torch.set_grad_enabled(grad),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=cache):
                            a=region(x,weight,(width,),1e-5)
                            b=torch.nn.functional.rms_norm(x,(width,),weight,1e-5)
                        torch.testing.assert_close(a,b,atol=.02 if dtype==torch.bfloat16 else 1e-5,rtol=.02 if dtype==torch.bfloat16 else 1e-5)
                        if grad:
                            ga=torch.autograd.grad(a.sum(),(x,weight));gb=torch.autograd.grad(b.sum(),(x,weight))
                            for p,q in zip(ga,gb):torch.testing.assert_close(p,q,atol=.03 if dtype==torch.bfloat16 else 3e-4,rtol=.03 if dtype==torch.bfloat16 else 3e-4)
    assert len(region.variants)==16
    assert torch._dynamo.config.recompile_limit==limit
