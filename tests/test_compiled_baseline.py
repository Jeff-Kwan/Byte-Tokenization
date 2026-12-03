import pytest
import copy
import torch
from torch import nn
from model.runtime.compiled_baseline import compile_baseline


@pytest.mark.extended
def test_compiled_loss_reporting_alias_retains_gradients(monkeypatch):
    original_compile=torch.compile
    monkeypatch.setattr(torch,'compile',lambda module,**kw:original_compile(module,backend='aot_eager',**kw))
    class Toy(nn.Module):
        def __init__(self):
            super().__init__();self.linear=nn.Linear(4,2);self.gates=nn.ModuleList()
        def forward(self,x,group_size=1):
            byte=self.linear(x).square().mean()
            return dict(loss=1.*byte,byte_loss=byte)
    torch.manual_seed(1)
    model=Toy();reference=copy.deepcopy(model);compiled=compile_baseline(model,4)
    opts=[torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.1) for m in [model,reference]]
    x=torch.randn(2,4)
    for _ in range(2):
        for opt in opts:opt.zero_grad(set_to_none=True)
        result=compiled(x)
        assert result['loss'].requires_grad
        assert not result['byte_loss'].requires_grad
        result['loss'].backward();reference(x)['loss'].backward()
        for a,b in zip(model.parameters(),reference.parameters()):torch.testing.assert_close(a.grad,b.grad)
        for opt in opts:opt.step()
        for a,b in zip(model.parameters(),reference.parameters()):torch.testing.assert_close(a,b)


@__import__('pytest').mark.skipif(not torch.cuda.is_available(),reason='CUDA training-step capture')
@pytest.mark.slow
def test_complete_step_replay_preserves_initial_state_and_updates():
    from model.runtime.static_baseline_step import StaticBaselineStep
    from experiments.tools.experiment import set_learning_rate
    class Toy(nn.Module):
        def __init__(self):
            super().__init__();self.net=nn.Sequential(nn.Linear(4,8),nn.SiLU(),nn.Linear(8,4));self.gates=nn.ModuleList()
        def forward(self,x,group_size=1):
            loss=self.net(x).float().square().mean()
            return dict(loss=loss,byte_loss=loss)
    torch.manual_seed(22)
    fast=Toy().cuda();reference=copy.deepcopy(fast)
    optimizer=torch.optim.AdamW(fast.parameters(),lr=.001,weight_decay=.1,fused=True,capturable=True)
    control=torch.optim.AdamW(reference.parameters(),lr=.001,weight_decay=.1)
    for opt in [optimizer,control]:
        for group in opt.param_groups:group['lr_multiplier']=1.
    x=torch.randn(2,4,device='cuda')
    compiled=compile_baseline(fast,4);ref=compile_baseline(reference,4)
    engine=StaticBaselineStep(fast,compiled,optimizer,x)
    for a,b in zip(fast.parameters(),reference.parameters()):torch.testing.assert_close(a,b,atol=0,rtol=0)
    assert all(float(optimizer.state[p]['step'])==0 for p in fast.parameters())
    for i,lr in enumerate([.001,.0006,.0001],1):
        tokens=torch.randn_like(x)
        set_learning_rate(optimizer,lr);set_learning_rate(control,lr)
        control.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):result=ref(tokens)
        result['loss'].backward();control.step()
        actual=engine(tokens)
        torch.testing.assert_close(actual['byte_loss'],result['byte_loss'],atol=1e-6,rtol=1e-5)
        for a,b in zip(fast.parameters(),reference.parameters()):
            torch.testing.assert_close(a.grad,b.grad,atol=3e-6,rtol=3e-4)
            torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
            assert float(optimizer.state[a]['step'])==i
            for key in ['exp_avg','exp_avg_sq']:
                torch.testing.assert_close(optimizer.state[a][key],control.state[b][key],atol=2e-6,rtol=3e-4)
    assert engine.calls==3
