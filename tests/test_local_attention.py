import pytest
import torch
from model.local_attention import LocalAttention
from model import ALiBiLocalAttention
from torch.nn.functional import scaled_dot_product_attention

pytestmark = pytest.mark.compile
@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention requires CUDA here")
@pytest.mark.parametrize("window,pe", [(128,"none"),(128,"rope"),(128,"alibi")])
def test_local_attention_matches_dense_output_and_gradients(window,pe):
 torch.manual_seed(3)
 m=(ALiBiLocalAttention(64,2,window) if pe == "alibi" else LocalAttention(64,2,window,pe)).cuda()
 x=torch.randn(2,73,64,device='cuda',requires_grad=True)
 actual=m(x)
 q,k,v=m.qkv(x).unflatten(-1,(3,2,32)).unbind(2)
 pos=torch.arange(73,device='cuda');mask=(pos[:,None]>=pos[None,:])&((pos[:,None]-pos[None,:])<window)
 if pe == "rope":
  angles = torch.arange(73,device="cuda")[:,None] / (10000 ** (torch.arange(0,32,2,device="cuda").float()/32))
  phase = torch.polar(torch.ones_like(angles), angles)[None,:,None,:]
  q = torch.view_as_real(torch.view_as_complex(q.contiguous().reshape(2,73,2,16,2)) * phase).flatten(-2)
  k = torch.view_as_real(torch.view_as_complex(k.contiguous().reshape(2,73,2,16,2)) * phase).flatten(-2)
 if pe == "alibi":
  bias = torch.tensor([1/16,1/256],device="cuda")[None,:,None,None] * (pos[None,:]-pos[:,None])
  mask = bias.masked_fill(~mask, -float("inf"))
 ref=m.out(scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),attn_mask=mask).transpose(1,2).flatten(2))
 torch.testing.assert_close(actual,ref,rtol=2e-4,atol=2e-4)
 dy=torch.randn_like(actual);ga=torch.autograd.grad(actual,(x,*m.parameters()),dy);gb=torch.autograd.grad(ref,(x,*m.parameters()),dy)
 for a,b in zip(ga,gb):torch.testing.assert_close(a,b,rtol=1e-3,atol=1e-3)
