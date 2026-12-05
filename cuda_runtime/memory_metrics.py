"""Preserve allocator reporting peaks across explicit diagnostic segments."""
import torch

_peaks={}

def _key(device=None):
    if device is None:return torch.cuda.current_device()
    if isinstance(device,int):return device
    return torch.device(device).index if torch.device(device).index is not None else torch.cuda.current_device()

def harvest(device=None):
    key=_key(device);old=_peaks.get(key,(0,0))
    pair=(torch.cuda.max_memory_allocated(device),torch.cuda.max_memory_reserved(device))
    _peaks[key]=tuple(max(a,b) for a,b in zip(old,pair))
    return pair

def reset_segment(device=None):
    harvest(device);torch.cuda.reset_peak_memory_stats(device)

def reset_peak_memory_stats(device=None):
    _peaks[_key(device)]=(0,0);torch.cuda.reset_peak_memory_stats(device)

def max_memory_allocated(device=None):
    harvest(device);return _peaks[_key(device)][0]

def max_memory_reserved(device=None):
    harvest(device);return _peaks[_key(device)][1]


def allocator_usage(device):
    """Host allocator counters only: no synchronization, snapshots or resets."""
    if torch.device(device).type != 'cuda':
        return None
    harvest(device)
    peak_allocated, peak_reserved = _peaks[_key(device)]
    return dict(allocated_bytes=torch.cuda.memory_allocated(device),
                reserved_bytes=torch.cuda.memory_reserved(device),
                peak_allocated_bytes=peak_allocated,
                peak_reserved_bytes=peak_reserved)


def private_pool_reserved(device=None):
    """Live reservation counters; unlike snapshots these contain no allocations/traces."""
    pools = torch.cuda.memory_stats_as_nested_dict(device).get('reserved_bytes_by_private_pools', {})
    return {tuple(pool): values['all']['current'] for pool, values in pools.items()
            if tuple(pool) != (0, 0)}
