"""Selected-route next-patch regression; targets never carry gradients."""
import torch
from torch import nn
from torch.nn import functional as F


class LatentNTP(nn.Module):
    def __init__(self, width, bottleneck=None):
        super().__init__()
        bottleneck = width // 2 if bottleneck is None else bottleneck
        if type(bottleneck) is not int or not 0 < bottleneck < width:
            raise ValueError('latent NTP bottleneck must be a positive integer smaller than coarse width')
        self.bottleneck = bottleneck
        self.use_compile = False
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.project = nn.Sequential(nn.Linear(width, bottleneck, bias=False),
                                     nn.Linear(bottleneck, width, bias=False))

    def forward(self, coarse, pooled, counts):
        if self.use_compile and coarse.is_cuda and not torch.compiler.is_compiling():
            if getattr(self, '_compiled_forward', None) is None:
                from cuda_runtime.compile import CompiledMethod
                self._compiled_forward = CompiledMethod('_forward')
            return self._compiled_forward(self, coarse, pooled, counts)
        return self._forward(coarse, pooled, counts)

    def _forward(self, coarse, pooled, counts):
        # Sum/count statistics combine valid neighboring patches across windows.
        prediction = self.project(self.norm(coarse[:, :-1]))
        target = pooled[:, 1:].detach().float()
        error = F.smooth_l1_loss(prediction.float(), target,
                                 beta=1., reduction='none').mean(-1)
        valid = torch.arange(error.size(1), device=error.device)[None] < (counts - 1)[:, None]
        sums = error.masked_fill(~valid, 0).sum(-1)
        return torch.stack((sums, valid.sum(-1).to(sums.dtype)), -1)


def latent_loss(stats):
    return stats[:, 0].sum() / stats[:, 1].sum().clamp_min(1)
