import math
import pytest
import torch
from torch.nn import functional as F
from model.emission import make_emission_gate


def test_softnorm_matches_formula_and_gradients():
    torch.manual_seed(13)
    gate=make_emission_gate(8,'mlp-softnorm',.25,weight_limit=4.)
    with torch.no_grad():gate[-1].weight.normal_()
    h=torch.randn(2,3,8,requires_grad=True)
    actual=gate(h)
    v=F.normalize(F.silu(gate[1](gate[0](h))),dim=-1)
    w=gate[-1].weight
    expected=F.linear(v,w*torch.rsqrt(1+w.square().sum()/16),gate[-1].bias)
    inputs=(h,*gate.parameters())
    ga=torch.autograd.grad(actual.sum(),inputs,retain_graph=True)
    gb=torch.autograd.grad(expected.sum(),inputs)
    torch.testing.assert_close(actual,expected)
    for a,b in zip(ga,gb):torch.testing.assert_close(a,b)


def test_softnorm_bound_initial_policy_and_zero_input():
    gate=make_emission_gate(8,'mlp-softnorm',.25)
    h=torch.randn(2,3,8)
    torch.testing.assert_close(gate(h),torch.full((2,3,1),math.log(1/3)))
    with torch.no_grad():gate[-1].weight.normal_(std=1000)
    assert ((gate(h)-gate[-1].bias).abs()<=4.00001).all()
    assert torch.isfinite(gate(torch.zeros_like(h))).all()


@pytest.mark.parametrize('limit',[0,-1,float('inf'),float('nan')])
def test_invalid_softnorm_limit(limit):
    with pytest.raises(ValueError,match='positive'):
        make_emission_gate(8,'mlp-softnorm',weight_limit=limit)


def test_centered_unit_activation_and_full_gate_formula():
    torch.manual_seed(19)
    gate=make_emission_gate(8,'mlp-centered-softnorm',.25)
    with torch.no_grad():gate[-1].weight.normal_()
    h=torch.randn(2,3,8,requires_grad=True)
    v=F.silu(gate[1](gate[0](h)))
    centered=F.normalize(v-v.mean(-1,keepdim=True),dim=-1)
    actual=gate[2](gate[1](gate[0](h)))
    torch.testing.assert_close(actual,centered)
    torch.testing.assert_close(actual.mean(-1),torch.zeros(2,3),atol=1e-7,rtol=0)
    torch.testing.assert_close(actual.norm(dim=-1),torch.ones(2,3))
    w=gate[-1].weight
    expected=F.linear(centered,w*torch.rsqrt(1+w.square().sum()/16),gate[-1].bias)
    result=gate(h)
    torch.testing.assert_close(result,expected)
    inputs=(h,*gate.parameters())
    ga=torch.autograd.grad(result.sum(),inputs,retain_graph=True)
    gb=torch.autograd.grad(expected.sum(),inputs)
    for a,b in zip(ga,gb):torch.testing.assert_close(a,b)
    zero=gate[2](torch.zeros_like(h))
    assert torch.isfinite(zero).all() and torch.count_nonzero(zero)==0


def test_centered_mlp_has_an_uncapped_output_projection():
    gate=make_emission_gate(8,'mlp-centered',.25)
    assert type(gate[-1]) is torch.nn.Linear
    h=torch.randn(2,3,8,requires_grad=True)
    with torch.no_grad():gate[-1].weight.normal_(std=100)
    v=F.silu(gate[1](gate[0](h)))
    v=F.normalize(v-v.mean(-1,keepdim=True),dim=-1)
    expected=F.linear(v,gate[-1].weight,gate[-1].bias)
    actual=gate(h)
    torch.testing.assert_close(actual,expected)
    a=torch.autograd.grad(actual.sum(),h,retain_graph=True)[0]
    b=torch.autograd.grad(expected.sum(),h)[0]
    torch.testing.assert_close(a,b)
