"""Whole-baseline compilation for fixed training batches, native validation."""
import torch
from torch import nn
from model.local_attention import LocalAttention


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
        return dict(loss=loss,byte_loss=byte_loss.detach(),coarse_loss=None,
                    route_loss=loss.detach().new_zeros(()),
                    actions=(),probabilities=(),eligible=())


def compile_baseline(model,length,mode="default"):
    if model.gates:
        raise ValueError('whole-baseline compilation does not accept emission gates')
    device=next(model.parameters()).device
    for module in model.modules():
        if isinstance(module,LocalAttention):module.prepare(length,device)
    return CompiledBaseline(model,mode)
