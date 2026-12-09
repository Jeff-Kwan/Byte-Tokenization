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
    from model.runtime.compilation import attention_resources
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


@pytest.mark.gpu
def test_variable_swa_does_not_recompile_per_length():
    """Middle-scale SWA must not specialize once per compressed length."""
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    from model.architecture.attention_hierarchy import LocalAttentionBlock
    from cuda_runtime.compile import CompiledMethod
    from torch._inductor import compile as inductor_compile
    module=LocalAttentionBlock(32,2,64).cuda()
    module.attention.prepare(1536,'cuda')
    resource=module.attention.block_mask
    graphs=[]
    def backend(graph,inputs):
        graphs.append(graph)
        return inductor_compile(graph,inputs)
    compiled=CompiledMethod('_forward',backend=backend)
    startup_graphs=None
    for length in range(256,1409,128):
        module.attention.prepare(length,torch.device('cuda',torch.cuda.current_device()))
        assert module.attention.block_mask is resource
        module.zero_grad(set_to_none=True)
        x=torch.randn(2,length,32,device='cuda',requires_grad=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            result=compiled(module,x)
        assert torch.isfinite(result).all()
        result.float().square().mean().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        if startup_graphs is None:startup_graphs=len(graphs)
        assert len(graphs)==startup_graphs
    assert startup_graphs>0


def test_local_mask_capacity_and_cropping(monkeypatch):
    import model.architecture.local_attention as local
    from torch.nn.attention.flex_attention import create_block_mask
    monkeypatch.setattr(local,'create_block_mask',
        lambda *args,**kwargs:create_block_mask(*args,**dict(kwargs,_compile=False)))
    module=local.LocalAttention(8,2,64)
    module.prepare(513,'cpu')
    original=module.block_mask
    for length in (127,128,129,257,513):
        module.prepare(length,'cpu')
        assert module.block_mask is original
        cropped=original._adjust(length,length)
        fresh=create_block_mask(original.mask_mod,None,None,length,length,device='cpu')
        assert cropped.seq_lengths==(length,length)
        for name in ('kv_num_blocks','q_num_blocks','full_kv_num_blocks','full_q_num_blocks'):
            torch.testing.assert_close(getattr(cropped,name),getattr(fresh,name))
        torch.testing.assert_close(cropped.to_dense(),fresh.to_dense())
    module.prepare(1025,'cpu')
    assert module.block_mask is not original
    assert original.seq_lengths==(1024,1024) # prior capture resources stay intact
