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
    # Shared fine preparation uses the same configured modules and gradients.
    shared=m.prepare_fine(fine)
    prepared=m.forward_prepared(shared,coarse,mask)
    torch.testing.assert_close(prepared,expected)
    direct_grad=torch.autograd.grad(m(fine,coarse,mask).sum(),tuple(m.parameters()),allow_unused=True)
    shared_grad=torch.autograd.grad(prepared.sum(),tuple(m.parameters()),allow_unused=True)
    for a,b in zip(direct_grad,shared_grad):
        assert (a is None)==(b is None)
        if a is not None:torch.testing.assert_close(a,b)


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
    normalized,q,k,v,patch,counts,indices=m.prepare(fine,coarse,mask)
    assert counts.shape[1]==indices.shape[1]==m.heads
    assert counts.stride(1)>0 and indices.stride(1)>0
    attended=_fourway(q,k,v,patch[:,:,0])
    expected=normalized+m.output(attended.transpose(1,2).reshape(1,3,7,8))
    torch.testing.assert_close(result, expected)
