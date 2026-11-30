"""Emission logit networks for causal sequence states."""
import math

from torch import nn
from torch.nn import functional as F


class UnitSiLU(nn.Module):
    def forward(self, x):
        return F.normalize(F.silu(x), dim=-1)


class CenteredUnitSiLU(nn.Module):
    def forward(self, x):
        v = F.silu(x)
        return F.normalize(v - v.mean(dim=-1, keepdim=True), dim=-1)


class SoftBoundedLinear(nn.Linear):
    """Smoothly bound the scalar head's weight norm; retain its learned bias."""
    def __init__(self, dim, limit=4.):
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError('gate weight limit must be finite and positive')
        super().__init__(dim, 1)
        self.limit = float(limit)

    def forward(self, x):
        weight = self.weight * (1 + self.weight.square().sum() / self.limit**2).rsqrt()
        return F.linear(x, weight, self.bias)


def make_emission_gate(dim, kind="linear", init_emit_prob=0.2, *, weight_limit=4.):
    """Return a scalar logit per state. The routing policy applies sigmoid."""
    if not 0 < init_emit_prob < 1:
        raise ValueError("init_emit_prob must be strictly between 0 and 1")
    if kind in ("mlp-softnorm", "mlp-centered-softnorm"):
        output = SoftBoundedLinear(dim, weight_limit)
        activation = UnitSiLU() if kind == 'mlp-softnorm' else CenteredUnitSiLU()
        gate = nn.Sequential(nn.RMSNorm(dim, eps=1e-5), nn.Linear(dim, dim), activation, output)
    elif kind == "mlp-centered":
        output = nn.Linear(dim, 1)
        gate = nn.Sequential(nn.RMSNorm(dim, eps=1e-5), nn.Linear(dim, dim), CenteredUnitSiLU(), output)
    elif kind == "mlp":
        output = nn.Linear(dim, 1)
        gate = nn.Sequential(nn.RMSNorm(dim, eps=1e-5), nn.Linear(dim, dim), nn.SiLU(), output)
    elif kind == "linear":
        gate = output = nn.Linear(dim, 1)
    else:
        raise ValueError(f"unknown emission gate: {kind}")
    nn.init.zeros_(output.weight)
    nn.init.constant_(output.bias, math.log(init_emit_prob / (1 - init_emit_prob)))
    return gate
