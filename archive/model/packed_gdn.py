"""Execute a complete upstream GDN stage on packed independent sequences."""
import torch
from torch.nn import functional as F


def packed_gdn(stage, sequence, lengths, *, pad_to_multiple=1):
    """Run [routes, slots, width] states using only each route's valid prefix.

    ``cu_seqlens`` resets both the upstream short convolutions and GDN memories.
    Optional alignment pads the total token count with a separate dummy sequence;
    it never extends or joins a real route. Returned padding is exactly zero.
    """
    if sequence.ndim != 3 or lengths.shape != sequence.shape[:1]:
        raise ValueError("expected [routes, slots, width] states and [routes] lengths")
    if pad_to_multiple < 1:
        raise ValueError("pad_to_multiple must be positive")
    routes, slots, width = sequence.shape
    valid = torch.arange(slots, device=sequence.device)[None] < lengths[:, None]
    index = valid.flatten().nonzero().flatten()
    if not index.numel():
        return sequence * 0
    if index.numel() == routes * slots:
        # Packing removes nothing here; keep upstream's fused dense kernels.
        return stage(inputs_embeds=sequence, use_cache=False).last_hidden_state

    packed = sequence.reshape(-1, width).index_select(0, index)[None]
    nonempty_lengths = lengths[lengths > 0]
    cumulative = F.pad(nonempty_lengths.cumsum(0, dtype=torch.int32), (1, 0))
    total = packed.size(1)
    padding = (-total) % pad_to_multiple
    if padding:
        packed = F.pad(packed, (0, 0, 0, padding))
        cumulative = torch.cat((cumulative, cumulative.new_tensor([total + padding])))
    result = stage(inputs_embeds=packed, cu_seqlens=cumulative,
                   use_cache=False).last_hidden_state[0, :total]
    return result.new_zeros(routes * slots, width).index_copy(0, index, result).view_as(sequence)
