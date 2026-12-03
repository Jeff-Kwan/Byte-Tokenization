"""Shared precision and inference-policy dispatch."""
from contextlib import nullcontext
import torch


def autocast(device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()



def score(model, tokens, config, **kwargs):
    if not getattr(model, "training", True):
        kwargs.setdefault("threshold", None if getattr(config, "stochastic_evaluation", False) else 0.5)
    return model(tokens, config.group_size, **kwargs)

