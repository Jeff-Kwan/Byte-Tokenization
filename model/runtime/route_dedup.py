"""Collision-free deduplication of sampled boundary masks within each window."""
import torch


def _restore_route_costs_native(selected, reward, first, compact):
    """Gather exact costs using a compact route-to-reward index map."""
    batch, _, length = selected.shape
    routes = first.size(1)
    if reward is None or reward.size(0) == 0:
        return selected.expand(batch, routes, length).contiguous()
    originals = compact[:reward.size(0)]
    positions = torch.arange(reward.size(0), device=first.device)
    lookup = torch.zeros(batch * routes, dtype=positions.dtype, device=first.device)
    lookup = lookup.scatter(0, originals, positions)
    source = first + torch.arange(batch, device=first.device)[:, None] * routes
    restored = reward[:, 0].index_select(0, lookup[source.flatten()]).reshape(batch, routes, length)
    return torch.where((first == 0)[..., None], selected.expand(batch, routes, length), restored)


_compiled_restore_route_costs = torch.compile(_restore_route_costs_native, fullgraph=True, dynamic=True)


@torch.no_grad()
def restore_route_costs(selected_costs, reward_costs, first, compact):
    """Restore original route multiplicity without altering reward bits or RNG.

    ``compact`` retains route_layout's fixed capacity including dummy entries;
    only its first reward_costs.size(0) entries describe actual reward rows.
    No tensor scalar is transferred to the host. Shape/empty-route branches are
    metadata only, and CPU execution uses the same native tensor formula.
    """
    batch, _, length = selected_costs.shape
    routes = first.size(1)
    if (selected_costs.size(1) != 1 or first.shape != (batch, routes)
            or compact.numel() != batch * (routes - 1)):
        raise ValueError('expected selected [B,1,L], first [B,G] and full compact [B*(G-1)]')
    if reward_costs is not None and (reward_costs.ndim != 3 or reward_costs.shape[1:] != (1, length)
                                    or reward_costs.dtype != selected_costs.dtype
                                    or reward_costs.device != selected_costs.device):
        raise ValueError('reward costs must match selected costs in length, dtype and device')
    function = _compiled_restore_route_costs if selected_costs.is_cuda else _restore_route_costs_native
    # Integer views prevent pointwise compiler promotions from canonicalizing
    # NaN payloads in noncanonical floating dtypes. These are views, not casts.
    # The canonical FP32 CE-cost path is bit-tested on CUDA and stays unchanged.
    bits = {torch.float16: torch.int16, torch.bfloat16: torch.int16,
            torch.float64: torch.int64}.get(selected_costs.dtype)
    if bits is not None:
        reward_bits = None if reward_costs is None else reward_costs.view(bits)
        return function(selected_costs.view(bits), reward_bits, first, compact).view(selected_costs.dtype)
    return function(selected_costs, reward_costs, first, compact)


@torch.compile(fullgraph=True, dynamic=True)
def first_occurrences(actions):
    routes = actions.size(1)
    equal = (actions[:, :, None] == actions[:, None, :]).all(-1)
    indices = torch.arange(routes, device=actions.device)
    return torch.where(equal, indices, routes).amin(-1)


@torch.compile(fullgraph=True, dynamic=True)
def route_layout(actions, deduplicate=True):
    """Fixed-capacity representatives plus three scalar execution capacities.

    Unlike ``nonzero``, sorting a sentinel-filled index vector has a static
    result shape and requires no CPU observation. Only the first metadata[0]
    entries of ``remaining`` are real. Dummy entries are valid zero indices so
    no out-of-bounds index can reach a speculative gather.
    """
    batch, routes, _ = actions.shape
    indices = torch.arange(routes, device=actions.device).expand(batch, -1)
    first = first_occurrences(actions) if deduplicate else indices
    counts = actions.sum(-1)
    keep = (first == indices) & (indices > 0)
    original = torch.arange(batch * routes, device=actions.device).reshape(batch, routes)
    selected = torch.where(keep, original, batch * routes).flatten().sort().values
    selected = selected[:batch * (routes - 1)]
    remaining = torch.where(selected < batch * routes, selected, 0)
    metadata = torch.stack((keep.sum(), counts[:, 0].max(),
                            torch.where(keep, counts, 0).max()))
    return first, remaining, metadata


def unique_routes(actions):
    """Return representative rows/masks and inverse, or three Nones if all unique."""
    batch, routes, _ = actions.shape
    first = first_occurrences(actions)
    indices = torch.arange(routes, device=actions.device)
    selected = (first == indices).flatten().nonzero().flatten()
    if selected.numel() == batch * routes:
        return None, None, None
    original = (first + torch.arange(batch, device=actions.device)[:, None] * routes).flatten()
    inverse = torch.searchsorted(selected, original)
    return selected // routes, actions.flatten(0, 1).index_select(0, selected), inverse
