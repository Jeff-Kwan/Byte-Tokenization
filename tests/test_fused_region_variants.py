"""Compilation context isolation calls real modules, with dynamic activation axes."""
import pytest
import torch
from torch import nn
from execution.compile import CompiledMethod


class Operation(nn.Module):
    def __init__(self,width):
        super().__init__();self.norm=nn.RMSNorm(width)
    def compute(self,x):return self.norm(x)


@pytest.mark.cpu
def test_semantic_cache_excludes_sequence_lengths(monkeypatch):
    functions=[]
    def compile(function,**kwargs):functions.append(function);return function
    monkeypatch.setattr(torch,'compile',compile)
    method=CompiledMethod('compute');module=Operation(8)
    for length in (7,11,19,7):
        x=torch.randn(2,length,8)
        torch.testing.assert_close(method(module,x),module.compute(x))
    assert len(method.variants)==1
    for width in (8,16):
        module=Operation(width)
        for grad in (False,True):
            for cache in (False,True):
                with torch.set_grad_enabled(grad),torch.autocast('cuda',enabled=False,cache_enabled=cache):
                    method(module,torch.randn(2,7,width,requires_grad=grad))
    assert len({id(f.__code__) for f in functions})==len(functions)
    assert len({f.__code__.co_name for f in functions})==len(functions)


@pytest.mark.extended
@pytest.mark.compile
def test_arithmetic_regions_compose_under_outer_compile():
    module=Operation(8);method=CompiledMethod('compute')
    def enclosing(x):return method(module,x)
    outer=torch.compile(enclosing,backend='eager',fullgraph=True,dynamic=True)
    for length in (7,11):
        x=torch.randn(2,length,8,requires_grad=True)
        a,b=outer(x),module.compute(x)
        torch.testing.assert_close(a,b)
        for left,right in zip(torch.autograd.grad(a.square().mean(),(x,*module.parameters())),
                              torch.autograd.grad(b.square().mean(),(x,*module.parameters()))):torch.testing.assert_close(left,right)
    assert not method.variants
