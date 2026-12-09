"""Causal sliding-window self-attention using compiled PyTorch FlexAttention."""
import torch
from torch import nn
from torch.nn.attention.flex_attention import create_block_mask


class LocalAttention(nn.Module):
    """QKV projection, local attention, output projection; ALiBi or no-position, no MLP."""

    def __init__(self, dim=64, heads=2, window=64, position_encoding="none"):
        super().__init__()
        if min(dim, heads, window) < 1 or dim % heads:
            raise ValueError('positive dimensions and a head count dividing width are required')
        if position_encoding not in ("none", "alibi"):
            raise ValueError("position_encoding must be none or alibi")
        self.position_encoding = position_encoding
        self.head_dim = dim // heads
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
        self.heads, self.window = heads, window
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        from model.runtime.compilation import CompiledAttention
        self.attention = CompiledAttention()
        self.block_mask = None
        self.mask_shape = None

    def prepare(self, length, device):
        device = torch.device(device)
        if device.type == 'cuda' and device.index is None:
            device = torch.device('cuda', torch.cuda.current_device())
        # Module-held metadata is static to Dynamo. Grow capacity, rather than
        # replacing it at every variable compressed length.
        if self.mask_shape is None or self.mask_shape[1] != device or self.mask_shape[0] < length:
            capacity = 1 << (max(128, length) - 1).bit_length()
            window = self.window
            def local_causal(batch, head, query, key):
                return (query >= key) & (query - key < window)
            self.block_mask = create_block_mask(local_causal, B=None, H=None,
                                                Q_LEN=capacity, KV_LEN=capacity, device=device,
                                                _compile=True)
            self.mask_shape = (capacity, device)

    def prepared_resources(self):
        """Resources read by a captured attention invocation."""
        return (self.block_mask,)

    def forward(self, x):
        if not torch.compiler.is_compiling():
            self.prepare(x.size(1), x.device)
        elif self.block_mask is None:
            raise RuntimeError('prepare attention resources before compiling a block')
        q, k, v = self.qkv(x).unflatten(-1, (3, self.heads, x.size(-1) // self.heads)).unbind(2)
        score_mod = None
        if self.position_encoding == "alibi":
            slopes = self.slopes
            def score_mod(score, batch, head, query, key):
                return score + slopes[head] * (key - query)
        # Flex requires exact logical lengths. Derive those symbolically from
        # the activation, not the static module-held mask's sequence lengths.
        mask = self.block_mask
        if mask is not None and x.size(1) != mask.seq_lengths[0]:
            mask = mask._adjust(x.size(1), x.size(1))
        y = self.attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), block_mask=mask, score_mod=score_mod)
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
