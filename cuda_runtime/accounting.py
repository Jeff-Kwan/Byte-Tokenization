"""Current CUDA private-pool reservation and deduplicated retained storage."""
import torch


def graph_pools(graphs):
    """All pools retained by the actual graphs, including shared existing pools."""
    return tuple(dict.fromkeys(tuple(pool) for graph in graphs for pool in graph.pools()
                               if tuple(pool) != (0, 0)))


def private_pool_reserved(device=None):
    """Live reservation counters; unlike snapshots these contain no allocations/traces."""
    pools = torch.cuda.memory_stats_as_nested_dict(device).get('reserved_bytes_by_private_pools', {})
    return {tuple(pool): values['all']['current'] for pool, values in pools.items()
            if tuple(pool) != (0, 0)}


def cache_footprint(entries, borrowed_storage=(), *, private_reserved=None):
    """Count shared pools and shared ordinary input storage once.

    Forward input buffers are allocated before capture. Borrowed producer buffers
    are charged to their producer, not again to this cache. Current native pool
    counters account graph pools that have grown since another capture.
    """
    seen=set();static_bytes=0;pools=set()
    for entry in entries.values():
        pools.update(graph_pools((entry.graph,)))
        for tensor in entry.inputs:
            storage=tensor.untyped_storage();key=(tensor.device,storage.data_ptr())
            if key not in seen and key not in borrowed_storage:
                seen.add(key);static_bytes+=storage.nbytes()
    reserved=private_pool_reserved() if private_reserved is None else private_reserved
    private_bytes=sum(reserved.get(pool,0) for pool in pools)
    return dict(private_pool_bytes=private_bytes,static_input_bytes=static_bytes,
                total_bytes=private_bytes+static_bytes)
