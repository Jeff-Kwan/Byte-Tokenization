"""Collision-free deduplication of sampled boundary masks within each window."""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['REWARD_ROWS'])
def _restore_route_costs_kernel(Selected, Reward, First, Compact, Output,
                                REWARD_ROWS, G: tl.constexpr, L: tl.constexpr,
                                CAPACITY: tl.constexpr, BC: tl.constexpr, BT: tl.constexpr,
                                SELECTED_B: tl.constexpr, SELECTED_T: tl.constexpr,
                                REWARD_B: tl.constexpr, REWARD_T: tl.constexpr,
                                FIRST_B: tl.constexpr, FIRST_G: tl.constexpr,
                                COMPACT_STRIDE: tl.constexpr):
    route = tl.program_id(0)
    batch = route // G
    representative = tl.load(First + batch * FIRST_B + (route % G) * FIRST_G)
    times = tl.program_id(1) * BT + tl.arange(0, BT)
    # All pointers carry integer bits, preserving even signed zero/NaN payloads.
    if representative == 0:
        values = tl.load(Selected + batch * SELECTED_B + times * SELECTED_T, times < L, 0)
    else:
        indices = tl.arange(0, BC)
        originals = tl.load(Compact + indices * COMPACT_STRIDE, indices < CAPACITY, -1)
        reward_row = tl.min(tl.where((indices < CAPACITY) & (originals == batch * G + representative),
                                     indices, CAPACITY), 0)
        values = tl.load(Reward + reward_row * REWARD_B + times * REWARD_T,
                         (times < L) & (reward_row < REWARD_ROWS), 0)
    tl.store(Output + route * L + times, values, times < L)


@torch.no_grad()
def restore_route_costs(selected_costs, reward_costs, first, compact):
    """Copy exact representative rewards back to the original sampled group.

    ``compact`` retains route_layout's full fixed capacity, including zero
    dummies. Only reward_costs' first dimension varies. No reward-count scalar
    is read from the device, and that dimension does not specialize the kernel.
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
    reward_rows = 0 if reward_costs is None else reward_costs.size(0)
    bit_types = {torch.float16: tl.uint16, torch.bfloat16: tl.uint16,
                 torch.float32: tl.uint32, torch.float64: tl.uint64}
    if (selected_costs.is_cuda and first.is_cuda and compact.is_cuda
            and selected_costs.dtype in bit_types):
        reward = selected_costs if reward_costs is None else reward_costs
        output = selected_costs.new_empty(batch, routes, length)
        bits = bit_types[selected_costs.dtype]
        _restore_route_costs_kernel[(batch * routes, triton.cdiv(length, 256))](
            triton.reinterpret(selected_costs, bits), triton.reinterpret(reward, bits), first, compact,
            triton.reinterpret(output, bits), reward_rows, routes, length, compact.numel(),
            triton.next_power_of_2(max(1, compact.numel())), 256,
            selected_costs.stride(0), selected_costs.stride(2), reward.stride(0), reward.stride(2),
            first.stride(0), first.stride(1), compact.stride(0), num_warps=4)
        return output
    rows = torch.arange(batch, device=selected_costs.device)
    table = selected_costs.new_empty(batch * routes, length)
    table[rows * routes] = selected_costs[:, 0]
    if reward_rows:
        table[compact[:reward_rows]] = reward_costs[:, 0]
    inverse = (first + rows[:, None] * routes).flatten()
    return table.index_select(0, inverse).unflatten(0, (batch, routes))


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
