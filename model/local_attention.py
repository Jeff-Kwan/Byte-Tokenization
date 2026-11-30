"""Causal sliding-window self-attention using compiled PyTorch FlexAttention."""
import torch
from torch import nn
from torch.nn.attention.flex_attention import create_block_mask, flex_attention


def _rotate_pair(q, k, cosine, sine):
    def rotate(x):
        even, odd = x[..., 0::2].float(), x[..., 1::2].float()
        return torch.stack((even * cosine - odd * sine,
                            even * sine + odd * cosine), dim=-1).flatten(-2).to(x.dtype)
    return rotate(q), rotate(k)


class LocalAttention(nn.Module):
    """QKV projection, local attention, output projection; optional RoPE or ALiBi, no MLP."""

    def __init__(self, dim=64, heads=2, window=64, position_encoding="none"):
        super().__init__()
        if min(dim, heads, window) < 1 or dim % heads:
            raise ValueError('positive dimensions and a head count dividing width are required')
        if position_encoding not in ("none", "rope", "alibi"):
            raise ValueError("position_encoding must be none, rope, or alibi")
        if position_encoding == "rope" and (dim // heads) % 2:
            raise ValueError("RoPE requires an even head dimension")
        self.position_encoding = position_encoding
        self.head_dim = dim // heads
        self.register_buffer("rope_cos", None, persistent=False)
        self.register_buffer("rope_sin", None, persistent=False)
        # Standard ALiBi slope construction, including non-power-of-two heads.
        def slopes(n):
            power = 2 ** (n.bit_length() - 1)
            start = 2 ** (-8 / power)
            values = [start ** (i + 1) for i in range(power)]
            if power != n:
                values += slopes(2 * power)[0::2][:n - power]
            return values
        self.register_buffer("slopes", torch.tensor(slopes(heads)), persistent=False)
        # Dynamic shapes let one compiled graph serve every sequence length.
        # Coarse lengths shift with sampled emission counts, and static graphs
        # (one per length) eventually hit dynamo's recompile limit, which
        # fullgraph=True turns into an aborting error.
        self.rotate = torch.compile(_rotate_pair, fullgraph=True, dynamic=True)
        self.heads, self.window = heads, window
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        from model.compiled_attention import CompiledAttention
        self.attention = CompiledAttention()
        self.block_mask = None
        self.mask_shape = None

    def prepare(self, length, device):
        shape = (length, torch.device(device))
        if self.mask_shape != shape:
            window = self.window
            def local_causal(batch, head, query, key):
                return (query >= key) & (query - key < window)
            self.block_mask = create_block_mask(local_causal, B=None, H=None,
                                                Q_LEN=length, KV_LEN=length, device=device,
                                                _compile=True)
            if self.position_encoding == "rope":
                frequency = 10000.0 ** (-torch.arange(0, self.head_dim, 2, device=device).float() / self.head_dim)
                angles = torch.arange(length, device=device).float()[:, None] * frequency
                self.rope_cos = angles.cos()[None, :, None, :]
                self.rope_sin = angles.sin()[None, :, None, :]
            self.mask_shape = shape

    def forward(self, x):
        self.prepare(x.size(1), x.device)
        q, k, v = self.qkv(x).unflatten(-1, (3, self.heads, x.size(-1) // self.heads)).unbind(2)
        if self.position_encoding == "rope":
            q, k = self.rotate(q, k, self.rope_cos, self.rope_sin)
        score_mod = None
        if self.position_encoding == "alibi":
            slopes = self.slopes
            def score_mod(score, batch, head, query, key):
                return score + slopes[head] * (key - query)
        y = self.attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), block_mask=self.block_mask, score_mod=score_mod)
        return self.out(y.transpose(1, 2).flatten(2))


class ALiBiLocalAttention(LocalAttention):
    """Compiled causal local-attention mixer with fixed standard ALiBi slopes.

    Maps [batch, length, dim] to the same shape. The window includes the
    current position. Includes QKV and output projections; normalization,
    residual connections and feed-forward layers belong to the calling block.
    Call prepare(length, device) before capturing a CUDA graph.
    """

    def __init__(self, dim=64, heads=2, window=128):
        super().__init__(dim=dim, heads=heads, window=window,
                         position_encoding="alibi")
