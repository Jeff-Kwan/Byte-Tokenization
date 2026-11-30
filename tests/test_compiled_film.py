import copy
import pytest
import torch
from model.scale_integration import FiLMFusion,align_completed


def test_film_formula_and_missing_context():
    m=FiLMFusion(32,64);m.use_compile=False
    fine=torch.randn(2,1,8,32);coarse=torch.randn(2,1,2,64)
    closed=torch.zeros(2,1,8,dtype=torch.bool);closed[:,:,2]=True;closed[:,:,6]=True
    a,b=align_completed(m.modulation(m.coarse_norm(coarse)),closed).chunk(2,-1)
    torch.testing.assert_close(m(fine,coarse,closed),m.skip_norm(fine)*(1+a)+b)
    torch.testing.assert_close(m(fine,coarse[:,:,:0],torch.zeros_like(closed)),m.skip_norm(fine))


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA compile')
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_compiled_fusion_gradients_and_adamw(dtype):
    torch.manual_seed(81);m=FiLMFusion(32,64).cuda();m.use_compile=True;ref=copy.deepcopy(m);ref.use_compile=False
    opts=[torch.optim.AdamW(x.parameters(),lr=.001) for x in (m,ref)]
    for n in (4,8,4):
        fine=torch.randn(2,1,32,32,device='cuda');coarse=torch.randn(2,1,n,64,device='cuda')
        mask=torch.zeros(2,1,32,device='cuda',dtype=torch.bool);mask[:,:,::32//n]=True
        outputs=[];grads=[]
        for model,opt in zip((m,ref),opts):
            opt.zero_grad(set_to_none=True);f=fine.clone().requires_grad_();c=coarse.clone().requires_grad_()
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=dtype==torch.bfloat16):y=model(f,c,mask)
            y.float().square().mean().backward();outputs.append(y.detach());grads.append((f.grad,c.grad))
        torch.testing.assert_close(*outputs,atol=.02,rtol=.02)
        for a,b in zip(*grads):torch.testing.assert_close(a,b,atol=.0002,rtol=.02)
        for a,b in zip(m.parameters(),ref.parameters()):torch.testing.assert_close(a.grad,b.grad,atol=.002,rtol=.02)
        for opt in opts:opt.step()
        delta=torch.cat([(a-b).detach().flatten() for a,b in zip(m.parameters(),ref.parameters())])
        norm=torch.cat([a.detach().flatten() for a in ref.parameters()]).norm()
        assert delta.norm()/norm < (.002 if dtype==torch.bfloat16 else .00001)
        for a,b in zip(m.parameters(),ref.parameters()):
            if dtype==torch.float32:torch.testing.assert_close(a,b,atol=.00002,rtol=.002)
            for key in ('exp_avg','exp_avg_sq'):torch.testing.assert_close(opts[0].state[a][key],opts[1].state[b][key],atol=.0002,rtol=.02)
