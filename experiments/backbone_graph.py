"""Capture the fixed-shape byte backbone for training."""
import torch
from torch import nn


class _ByteBackbone(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, tokens):
        return self.backbone(input_ids=tokens).last_hidden_state


def capture_byte_backbone(model, batch_size, length, device):
    """Return a tensor-only training callable sharing the model's backbone parameters."""
    backbone = _ByteBackbone(model.scales[0])
    tokens = torch.zeros(batch_size, length, device=device, dtype=torch.long)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        return torch.cuda.make_graphed_callables(backbone, (tokens,), num_warmup_iters=2)
