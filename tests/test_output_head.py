"""The actual configured norm/readout own the byte objective in every mode."""
import copy,math
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from model.objective.routed import RoutedByteModel
from cuda_runtime.compile import CompiledMethod


def head(width,vocab,kind):
    m=RoutedByteModel()
    m.out_norm=(nn.LayerNorm(width,eps=.03) if kind=='layer' else nn.RMSNorm(width,eps=.002))
    m.readout=nn.Linear(width,vocab,bias=True)
    return m


@pytest.mark.parametrize('width,vocab,kind',[(8,17,'layer'),(32,256,'rms'),(63,127,'layer')])
def test_actual_output_modules_gradients_and_optimizer(width,vocab,kind):
    torch.manual_seed(93)
    m=head(width,vocab,kind);reference=copy.deepcopy(m)
    x=torch.randn(2,1,7,width,requires_grad=True);y=x.detach().clone().requires_grad_()
    tokens=torch.randint(vocab,(2,7))
    scores,costs=m._byte_objective([x],tokens)
    expected=reference.readout(reference.out_norm(y))
    ce=F.cross_entropy(expected[:,:,:-1].reshape(-1,vocab).float(),tokens[:,1:].flatten(),reduction='none').reshape(2,1,6)
    torch.testing.assert_close(scores,expected)
    torch.testing.assert_close(costs,F.pad(ce,(1,0),value=math.log(256)))
    costs.sum().backward();ce.sum().backward()
    torch.testing.assert_close(x.grad,y.grad)
    for p,q in zip(m.parameters(),reference.parameters()):torch.testing.assert_close(p.grad,q.grad)
    for model in (m,reference):torch.optim.AdamW(model.parameters(),lr=.001).step()
    for p,q in zip(m.parameters(),reference.parameters()):torch.testing.assert_close(p,q)


@pytest.mark.extended
@pytest.mark.compile
def test_output_method_compiles_actual_modules():
    m=head(8,17,'layer');reference=copy.deepcopy(m)
    compiler=CompiledMethod('_byte_objective',backend='eager')
    for length in (7,11):
        x=torch.randn(2,1,length,8,requires_grad=True);y=x.detach().clone().requires_grad_()
        tokens=torch.randint(17,(2,length))
        a,loss=compiler(m,[x],tokens);b,want=reference._byte_objective([y],tokens)
        torch.testing.assert_close(a,b);torch.testing.assert_close(loss,want)
        for p,q in zip(torch.autograd.grad(loss.sum(),(x,*m.parameters())),
                       torch.autograd.grad(want.sum(),(y,*reference.parameters()))):torch.testing.assert_close(p,q)
