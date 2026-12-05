"""Selected-route next-patch regression; targets never carry gradients."""
import torch
from torch import nn
from torch.nn import functional as F


class LatentNTP(nn.Module):
    def __init__(self, width, kind, target="next"):
        super().__init__()
        if target not in ('next', 'residual'):
            raise ValueError('latent NTP target must be next or residual')
        self.target = target
        self.use_compile = False
        self.norm = nn.RMSNorm(width, eps=1e-5)
        if kind == 'dense':
            self.project = nn.Linear(width, width, bias=False)
        elif kind == 'low_rank' and width >= 2 and width % 2 == 0:
            self.project = nn.Sequential(nn.Linear(width, width // 2, bias=False),
                                         nn.Linear(width // 2, width, bias=False))
        else:
            raise ValueError('latent NTP requires dense or low_rank (even coarse width)')

    def forward(self, coarse, pooled, counts):
        if self.use_compile and coarse.is_cuda and not torch.compiler.is_compiling():
            if getattr(self, '_compiled_forward', None) is None:
                from cuda_runtime.compile import CompiledMethod
                self._compiled_forward = CompiledMethod('_forward')
            return self._compiled_forward(self, coarse, pooled, counts)
        return self._forward(coarse, pooled, counts)

    def _forward(self, coarse, pooled, counts):
        # Per-window sums/counts allow ceiling masking without changing byte costs.
        prediction = self.project(self.norm(coarse[:, :-1]))
        target = pooled[:, 1:].detach().float()
        if self.target == 'residual':
            target = target - pooled[:, :-1].detach().float()
        error = F.smooth_l1_loss(prediction.float(), target,
                                 beta=1., reduction='none').mean(-1)
        valid = torch.arange(error.size(1), device=error.device)[None] < (counts - 1)[:, None]
        sums = error.masked_fill(~valid, 0).sum(-1)
        return torch.stack((sums, valid.sum(-1).to(sums.dtype)), -1)


def latent_loss(stats):
    return stats[:, 0].sum() / stats[:, 1].sum().clamp_min(1)
