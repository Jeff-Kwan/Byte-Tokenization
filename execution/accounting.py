"""Reward-cache residency accounting, independent of GPU capacity limits."""
def cache_footprint(pool_bytes, entries, borrowed_storage=()):
    seen=set();static_bytes=0
    for entry in entries.values():
        for tensor in entry[1]:
            storage=tensor.untyped_storage();key=(tensor.device,storage.data_ptr())
            if key not in seen and key not in borrowed_storage:
                seen.add(key);static_bytes+=storage.nbytes()
    private_bytes=sum(pool_bytes.values())
    return dict(private_pool_bytes=private_bytes,static_input_bytes=static_bytes,
                total_bytes=private_bytes+static_bytes)
