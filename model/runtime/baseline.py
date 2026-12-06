"""Whole-baseline compilation and fixed-shape complete AdamW-step replay."""
import torch
from torch import nn
from model.runtime.compilation import attention_resources


class BaselineLoss(nn.Module):
    def __init__(self,model):
        super().__init__()
        self.model=model

    def forward(self,tokens):
        result=self.model(tokens,1)
        # Keep both outputs differentiable inside AOTAutograd. Detaching a
        # numerically aliased reporting output here can detach the loss too.
        return result['loss'],result['byte_loss']


class CompiledBaseline(nn.Module):
    def __init__(self,model,mode="default"):
        super().__init__()
        self.loss_model=torch.compile(BaselineLoss(model),fullgraph=True,dynamic=False,mode=mode)

    def forward(self,tokens,group_size=1):
        loss,byte_loss=self.loss_model(tokens)
        return dict(loss=loss,byte_loss=byte_loss.detach(),
                    route_loss=loss.detach().new_zeros(()),
                    actions=(),probabilities=(),eligible=())


def compile_baseline(model,length,mode="default"):
    if model.gates:
        raise ValueError('whole-baseline compilation does not accept emission gates')
    device=next(model.parameters()).device
    attention_resources([model],length,device)
    return CompiledBaseline(model,mode)


class StaticBaselineStep:
    def __init__(self, model, compiled, optimizer, tokens):
        if model.gates:
            raise ValueError('static baseline step requires a gate-free model')
        if not tokens.is_cuda:
            raise ValueError('static training step requires CUDA tokens')
        self.attention_resources=attention_resources([model],tokens.size(1),tokens.device)
        self.model,self.compiled,self.optimizer=model,compiled,optimizer
        self.tokens=tokens.detach().clone()
        self.shape,self.stride=tokens.shape,tokens.stride()
        self.params=tuple(model.parameters())
        for group in optimizer.param_groups:
            if not group['capturable'] or not group['fused']:
                raise ValueError('static step requires fused capturable AdamW')
            if not isinstance(group['lr'],torch.Tensor):
                group['lr']=torch.tensor(group['lr'],device=tokens.device)
        rates=[group['lr'].clone() for group in optimizer.param_groups]
        weights=[p.detach().clone() for p in self.params]
        states={p:{key:value.clone() if isinstance(value,torch.Tensor) else value for key,value in optimizer.state[p].items()} for p in self.params}
        for group in optimizer.param_groups:group['lr'].zero_()
        def body():
            optimizer.zero_grad(set_to_none=False)
            with torch.autocast('cuda',dtype=torch.bfloat16):result=compiled(self.tokens,1)
            result['loss'].backward()
            torch.nn.utils.clip_grad_norm_(self.params, 1.0)
            optimizer.step()
            self.byte_loss=result['byte_loss']
            self.loss=result['loss'].detach()
        current=torch.cuda.current_stream(tokens.device)
        warm=torch.cuda.Stream(device=tokens.device);warm.wait_stream(current)
        with torch.cuda.stream(warm):
            for _ in range(3):body()
        current.wait_stream(warm);current.synchronize()
        if any(p.grad is None for p in self.params):
            raise ValueError('all baseline parameters must participate in the loss')
        self.graph=torch.cuda.CUDAGraph()
        # PyTorch2.15 validates backward AccumulateGrad stream ownership.
        # Warmup and capture must use the SAME stream, not the graph helper's
        # implicit capture stream, so cached autograd nodes remain valid.
        with torch.cuda.graph(self.graph, stream=warm):body()
        # Capture/warmup must not count as training updates. Keep storage
        # addresses fixed while restoring weights, moments, counters and LR.
        with torch.no_grad():
            for p,saved in zip(self.params,weights):p.copy_(saved);p.grad.zero_()
            for p in self.params:
                for key,value in optimizer.state[p].items():
                    if isinstance(value,torch.Tensor):
                        if key in states[p]:value.copy_(states[p][key])
                        else:value.zero_()
            for group,rate in zip(optimizer.param_groups,rates):group['lr'].copy_(rate)
        self.calls=0

    def __call__(self,tokens):
        if tokens.shape!=self.shape or tokens.stride()!=self.stride:
            raise ValueError('static baseline replay requires its captured batch shape/stride')
        self.tokens.copy_(tokens,non_blocking=True)
        self.graph.replay();self.calls+=1
        return dict(byte_loss=self.byte_loss,loss=self.loss,
                    route_loss=None,actions=(),probabilities=(),eligible=())
