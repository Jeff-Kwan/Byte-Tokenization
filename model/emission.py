"""Emission logit networks for causal sequence states."""
import math

from torch import nn


def make_emission_gate(dim, kind="linear", init_emit_prob=0.2):
    """Return a scalar logit per state. The routing policy applies sigmoid."""
    if not 0 < init_emit_prob < 1:
        raise ValueError("init_emit_prob must be strictly between 0 and 1")
    if kind == "mlp":
        output = nn.Linear(dim, 1)
        gate = nn.Sequential(nn.RMSNorm(dim, eps=1e-5), nn.Linear(dim, dim), nn.SiLU(), output)
    elif kind == "linear":
        gate = output = nn.Linear(dim, 1)
    else:
        raise ValueError(f"unknown emission gate: {kind}")
    nn.init.zeros_(output.weight)
    nn.init.constant_(output.bias, math.log(init_emit_prob / (1 - init_emit_prob)))
    return gate
