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
    assert isinstance(m,LocalAttention)
    resources=attention_resources([m],17,torch.device('cpu'))
    assert len(resources)==1 and m.block_mask is None
    old=m.rope_cos
    m.prepare(33,'cpu')
    assert resources[0][1] is old and m.rope_cos is old
    m.prepare(old.size(1)+1,'cpu')
    assert resources[0][1] is old and m.rope_cos is not old
    with pytest.raises(ValueError):GlobalAttention(position_encoding='alibi')


def test_coarse_right_padding_does_not_change_valid_prefix():
    m=GlobalAttention(64,2,'rope')
    x=torch.randn(2,17,64)
    prefix=m(x)
    padded=torch.nn.functional.pad(x,(0,0,0,47))
    torch.testing.assert_close(prefix,m(padded)[:,:17])


def test_coarse_factory_checkpoint_and_rng():
    from profiling.model_setup import config
    from experiments.tools.experiment import models
    from model.architecture.local_attention import ALiBiLocalAttention
    c=config();c.compile=False;c.coarse_mixer='swa'
    torch.manual_seed(52);old=next(iter(models(c,torch.device('cpu')).values()))
    state=torch.random.get_rng_state()
    c.coarse_mixer='global-rope'
    torch.manual_seed(52);new=next(iter(models(c,torch.device('cpu')).values()))
    assert torch.equal(state,torch.random.get_rng_state())
    assert isinstance(new.stages[0][0].attention,ALiBiLocalAttention)
    assert isinstance(new.post[0].attention,ALiBiLocalAttention)
    for layer in new.stages[1]:
        assert isinstance(layer.attention,GlobalAttention)
        assert layer.attention.backend=='flash' and layer.attention.position_encoding=='rope'
    for k,v in old.state_dict().items():torch.testing.assert_close(v,new.state_dict()[k])
    restored=next(iter(models(c,torch.device('cpu')).values()))
    restored.load_state_dict(new.state_dict())
    assert isinstance(restored.stages[1][0].attention,GlobalAttention)


@pytest.mark.compile
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA replay')
def test_regional_rope_replay_gradients_and_optimizer():
    import copy
    from model.runtime.region_graph import capture_region,attention_resources
    torch.set_num_threads(1);torch.manual_seed(7)
    fast=GlobalAttention(64,2,'rope',backend='flash').cuda()
    native=copy.deepcopy(fast);native.use_compile=False
    opts=[torch.optim.AdamW(m.parameters(),lr=.001) for m in (fast,native)]
    graphs={}
    for length in (128,256,128):
        x=torch.randn(2,length,64,device='cuda',requires_grad=True)
        z=x.detach().clone().requires_grad_()
        if length not in graphs:
            resources=attention_resources([fast],length,x.device)
            graphs[length]=(capture_region(fast,(x,)),resources)
        for opt in opts:opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            a=graphs[length][0](x);b=native(z)
        torch.testing.assert_close(a,b,atol=.01,rtol=.02)
        a.float().square().mean().backward();b.float().square().mean().backward()
        torch.testing.assert_close(x.grad,z.grad,atol=2e-5,rtol=.03)
        for p,q in zip(fast.parameters(),native.parameters()):
            torch.testing.assert_close(p.grad,q.grad,atol=.0002,rtol=.03)
        for opt in opts:opt.step()
        for p,q in zip(fast.parameters(),native.parameters()):
            torch.testing.assert_close(p,q,atol=.0001,rtol=.01)
            for key in ('exp_avg','exp_avg_sq'):
                torch.testing.assert_close(opts[0].state[p][key],opts[1].state[q][key],atol=2e-5,rtol=.03)
