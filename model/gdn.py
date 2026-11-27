"""Construct the byte models from the pinned Flash Linear Attention source."""
from pathlib import Path
import sys

import torch
from torch import nn
from transformers.modeling_outputs import CausalLMOutput

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor" / "flash-linear-attention"))
from fla.models.gated_deltanet import GatedDeltaNetConfig, GatedDeltaNetForCausalLM, GatedDeltaNetModel


def byte_config(dim, head_dim, depth):
    if dim <= 0 or head_dim <= 0 or dim % head_dim or depth < 1:
        raise ValueError("expected positive depth and a head dimension that divides the width")
    return GatedDeltaNetConfig(
        vocab_size=256, hidden_size=dim, head_dim=head_dim, num_heads=dim // head_dim,
        num_hidden_layers=depth, max_position_embeddings=8192, use_cache=False,
        bos_token_id=None, eos_token_id=None,
    )


def make_scale(dim, head_dim, depth, *, continuous=False):
    model = GatedDeltaNetModel(byte_config(dim, head_dim, depth))
    if continuous:
        # These scales receive pooled vectors through upstream's inputs_embeds API.
        model.embeddings = None
    return model


class ByteTapReadout(nn.Module):
    """Requested byte-resolution skip readout on an upstream backbone."""

    def __init__(self, config, taps):
        super().__init__()
        self.backbone = GatedDeltaNetModel(config)
        self.taps = taps
        self.norms = nn.ModuleList(nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
                                   for _ in taps[:-1])
        self.readout = nn.Linear(len(taps) * config.hidden_size, config.vocab_size, bias=False)
        nn.init.normal_(self.readout.weight, std=config.initializer_range)

    def forward(self, input_ids):
        states = self.backbone(input_ids=input_ids, output_hidden_states=True)
        features = [norm(states.hidden_states[i]) for i, norm in zip(self.taps[:-1], self.norms)]
        # The backbone has already applied its final learned RMSNorm to the last tap.
        features.append(states.last_hidden_state)
        return CausalLMOutput(logits=self.readout(torch.cat(features, dim=-1)))


def make_byte_model(dim, head_dim, depth, taps=None):
    config = byte_config(dim, head_dim, depth)
    if taps is None or tuple(taps) == (depth,):
        return GatedDeltaNetForCausalLM(config)
    if sorted(set(taps)) != list(taps) or not taps or taps[0] < 1 or taps[-1] != depth:
        raise ValueError("readout taps must increase and end at the final layer")
    return ByteTapReadout(config, tuple(taps))
