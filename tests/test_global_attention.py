import pytest
import torch
from model.architecture.global_attention import GlobalAttention


@pytest.mark.parametrize('position', ['none', 'rope'])
def test_global_causal_formula_and_gradients(position):
    torch.manual_seed(3)
    m=GlobalAttention(32,2,position)
    x=torch.randn(2,17,32,requires_grad=True)
    y=m(x)
    changed=x.detach().clone(); changed[:,9:]+=10
    torch.testing.assert_close(y[:,:9],m(changed)[:,:9])
    from model.architecture.global_attention import _rotate_pair
    q,k,v=m.qkv(x).unflatten(-1,(3,2,16)).unbind(2)
    if position=='rope':q,k=_rotate_pair(q,k,m.rope_cos[:,:x.size(1)],m.rope_sin[:,:x.size(1)])
    q,k,v=[a.transpose(1,2) for a in (q,k,v)]
    score=(q@k.transpose(-1,-2))/4
    mask=torch.ones(17,17,dtype=torch.bool).tril()
    expected=m.out((score.masked_fill(~mask,float('-inf')).softmax(-1)@v).transpose(1,2).flatten(2))
    torch.testing.assert_close(y,expected)
    a=torch.autograd.grad(y.square().sum(),x,retain_graph=True)[0]
    b=torch.autograd.grad(expected.square().sum(),x)[0]
    torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)


def test_no_dense_mask_and_replay_adapter_contract():
    from model.architecture.local_attention import LocalAttention
    from model.runtime.region_graph import attention_resources
    m=GlobalAttention(32,2)
    assert not isinstance(m,LocalAttention)
    assert callable(m.prepared_resources)
    resources=attention_resources([m],17,torch.device('cpu'))
    assert len(resources)==1 and len(resources[0])==2
    old=m.rope_cos
    m.prepare(33,'cpu')
    assert resources[0][0] is old and m.rope_cos is old
    m.prepare(old.size(1)+1,'cpu')
    assert resources[0][0] is old and m.rope_cos is not old
    with pytest.raises(ValueError):GlobalAttention(position_encoding='alibi')
