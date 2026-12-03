"""Fusion compilation traces the actual module configuration and methods."""
import copy
import pytest
import torch
from model.architecture.scale_integration import FiLMFusion, CoModulationFusion, align_completed
from model.architecture.slot_fusion import SlotCrossAttentionFusion, _fourway
from cuda_runtime.compile import CompiledMethod


@pytest.mark.parametrize('kind', ['film', 'co-modulation'])
def test_fusion_uses_actual_norm_eps_and_projection_bias(kind):
    torch.manual_seed(38)
    m = FiLMFusion(4, 6) if kind == 'film' else CoModulationFusion(4, 6)
    m.skip_norm.eps = .03
    m.coarse_norm.eps = .2
    project = 'modulation' if kind == 'film' else 'coarse_project'
    original = getattr(m, project)
    changed = torch.nn.Linear(6, 8, bias=True)
    changed.weight.data.copy_(original.weight)
    setattr(m, project, changed)
    fine = torch.randn(1, 1, 7, 4)
    coarse = torch.randn(1, 2, 2, 6)
    mask = torch.zeros(1, 2, 7, dtype=torch.bool);mask[..., 1] = True;mask[..., 5] = True
    u1,u2 = align_completed(getattr(m, project)(m.coarse_norm(coarse)), mask).chunk(2, -1)
    if kind == 'film':
        expected = m.skip_norm(fine) * (1 + u1) + u2
    else:
        m.fine_project = torch.nn.Sequential(m.fine_project, torch.nn.Tanh())
        v1,v2 = m.fine_project(m.skip_norm(fine)).chunk(2, -1)
        expected = (1 + u1) * v1 + (1 + v2) * u2
    torch.testing.assert_close(m(fine, coarse, mask), expected)


def test_slot_projection_order_and_actual_finish_module():
    m = SlotCrossAttentionFusion(8, 12, heads=2, backend='native')
    calls=[]
    m.query.register_forward_pre_hook(lambda module, args: calls.append(('fine', args[0].shape)))
    m.memory.register_forward_pre_hook(lambda module, args: calls.append(('coarse', args[0].shape)))
    m.coarse_norm.eps=.2;m.slot_norm.eps=.07
    m.output=torch.nn.Sequential(m.output, torch.nn.Tanh())
    fine=torch.randn(1,1,7,8);coarse=torch.randn(1,3,2,12)
    mask=torch.zeros(1,3,7,dtype=torch.bool);mask[...,1]=True;mask[...,5]=True
    result=m(fine,coarse,mask)
    assert calls == [('fine',torch.Size([1,1,7,8])),('coarse',torch.Size([1,3,2,12]))]
    normalized,q,k,v,patch,*_=m.prepare(fine,coarse,mask)
    attended=_fourway(q,k,v,patch[:,:,0])
    expected=normalized+m.output(attended.transpose(1,2).reshape(1,3,7,8))
    torch.testing.assert_close(result, expected)


@pytest.mark.compile
@pytest.mark.parametrize('kind', ['film', 'co-modulation', 'slot'])
def test_authoritative_methods_trace_with_eager_backend_and_own_gradients(kind):
    torch.manual_seed(39)
    module = (FiLMFusion(8,12) if kind == 'film' else CoModulationFusion(8,12)
              if kind == 'co-modulation' else SlotCrossAttentionFusion(8,12,heads=2,backend='native'))
    other=copy.deepcopy(module)
    method = '_fuse' if kind != 'slot' else 'prepare'
    compiled=CompiledMethod(method,backend='eager')
    finish=CompiledMethod('finish',backend='eager') if kind=='slot' else None
    for length,n in [(7,2),(11,3),(5,0)]:
        fine=torch.randn(1,1,length,8,requires_grad=True)
        coarse=torch.randn(1,2,n,12,requires_grad=True)
        x=fine.detach().clone().requires_grad_();c=coarse.detach().clone().requires_grad_()
        masks=torch.zeros(1,2,length,dtype=torch.bool)
        if n:masks[...,-n:]=True
        if kind=='slot':
            norm,q,k,v,patch,*_=compiled(module,fine,coarse,masks)
            actual=finish(module,_fourway(q,k,v,patch[:,:,0]),norm,False)
        else:
            actual=compiled(module,fine,coarse,masks,False)
        expected=other(x,c,masks)
        torch.testing.assert_close(actual,expected)
        ga=torch.autograd.grad(actual.square().mean(),(fine,coarse,*module.parameters()),allow_unused=True)
        gb=torch.autograd.grad(expected.square().mean(),(x,c,*other.parameters()),allow_unused=True)
        for a,b in zip(ga,gb):
            assert (a is None)==(b is None)
            if a is not None:torch.testing.assert_close(a,b)
