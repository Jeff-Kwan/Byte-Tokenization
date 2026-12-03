"""Emission logit networks for causal sequence states."""
import math

from torch import nn
from torch.nn import functional as F


def make_emission_gate(dim, init_emit_prob=0.2):
    """Return a scalar logit per state. The routing policy applies sigmoid.

    The linear gate is the only supported emission gate (the historical MLP and
    soft-normalized variants were pruned with the methodology cleanup).
    """
    if not 0 < init_emit_prob < 1:
        raise ValueError("init_emit_prob must be strictly between 0 and 1")
    output = nn.Linear(dim, 1)
    nn.init.zeros_(output.weight)
    nn.init.constant_(output.bias, math.log(init_emit_prob / (1 - init_emit_prob)))
    return output
