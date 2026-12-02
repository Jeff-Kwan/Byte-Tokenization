import argparse,json
from pathlib import Path
import pytest
import torch
from experiments.experiment import models
from model.attention_hierarchy import LocalAttentionBlock
from model.global_attention import GlobalAttention

@pytest.mark.compile
@pytest.mark.skipif(not torch.cuda.is_available(),reason='FlexAttention backward requires CUDA')
@pytest.mark.parametrize('kind',['baseline','hierarchy'])
def test_expanded_middle_factory_forward_backward_and_reload(kind):
    torch.set_num_threads(1);torch.manual_seed(17)
    c=argparse.Namespace(**json.loads(Path(f'configs/pg19-{kind}-128-256-128.json').read_text()))
    c.compile=False;c.fused_regions=False
    m=next(iter(models(c,torch.device('cuda')).values()))
    blocks=[b for b in m.modules() if isinstance(b,LocalAttentionBlock)]
    assert [b.attention.qkv.in_features for b in blocks]==[128,256,256,128]
    assert all(b.attention.heads==4 for b in blocks)
    assert [isinstance(b.attention,GlobalAttention) for b in blocks]==[False,True,True,False]
    assert m.embedding.embedding_dim==128 and m.readout.in_features==128
    tokens=torch.randint(256,(2,128),device='cuda');masks=(torch.rand(2,3,128,device='cuda')<.4,)
    kwargs={'actions':masks} if kind=='hierarchy' else {}
    with torch.autocast('cuda',dtype=torch.bfloat16):result=m(tokens,3,**kwargs)
    assert torch.isfinite(result['loss'])
    result['loss'].backward()
    for block in blocks:
        assert block.attention.qkv.weight.grad is not None
        assert torch.isfinite(block.attention.qkv.weight.grad).all()
    opt=torch.optim.AdamW(m.parameters(),lr=1e-4);opt.step()
    restored=next(iter(models(c,torch.device('cuda')).values()));restored.load_state_dict(m.state_dict())
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        torch.testing.assert_close(m(tokens,3,**kwargs)['loss'],restored(tokens,3,**kwargs)['loss'])
