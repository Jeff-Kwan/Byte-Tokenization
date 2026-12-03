"""Corpus windows and deterministic training-batch construction."""
import math
from pathlib import Path
import numpy as np
import torch


def open_bytes(data, split):
    return np.memmap(Path(data) / f"{split}.bin", dtype=np.uint8, mode="r")



def offsets(stream, length, count, rng):
    if len(stream) < length:
        raise ValueError(f"requested {length} bytes from a {len(stream)}-byte split")
    return rng.integers(0, len(stream) - length + 1, size=count).tolist()



def windows(stream, starts, length, device):
    batch = np.stack([stream[start:start + length] for start in starts])
    return torch.from_numpy(batch).to(device=device).long()



def book_windows(data, split, stream_size, length, *, drop_tails=False):
    boundaries = np.load(Path(data) / f"{split}_offsets.npy", allow_pickle=False)
    if (boundaries.ndim != 1 or boundaries.dtype.kind not in "iu" or len(boundaries) < 2
            or boundaries[0] != 0 or boundaries[-1] != stream_size
            or np.any(boundaries[1:] < boundaries[:-1])):
        raise ValueError(f"invalid book offsets for {split}")
    return {start: min(length, int(end) - start)
            for begin, end in zip(boundaries[:-1], boundaries[1:])
            for start in range(int(begin), int(end), length)
            if not drop_tails or start + length <= end}



def filter_all_nul_windows(stream, lengths):
    """Exclude only windows entirely equal to byte0; never rewrite source bytes."""
    kept = {}; excluded = []
    for start, length in lengths.items():
        if np.any(stream[start:start + length]): kept[start] = length
        else: excluded.append(start)
    return kept, excluded



def training_windows(config, stream):
    """Use the trainer's within-book window and all-NUL filtering policy."""
    if not config.within_book:
        return None, []
    lengths = book_windows(config.data, 'train', len(stream), config.length,
                           drop_tails=config.drop_book_tails)
    if config.filter_all_nul_windows:
        return filter_all_nul_windows(stream, lengths)
    return lengths, []



def training_batches(config, stream, rng, starts=None):
    if config.epochs is None and starts is None:
        for _ in range(config.steps):
            yield offsets(stream, config.length, config.batch_size, rng)
        return
    if starts is None:
        starts = np.arange(0, len(stream), config.length)
    batches_per_pass = (len(starts) // config.batch_size if getattr(config, "drop_book_tails", False)
                        else math.ceil(len(starts) / config.batch_size))
    if not batches_per_pass:
        raise ValueError("no complete training batch available")
    passes = config.epochs or math.ceil(config.steps / batches_per_pass)
    emitted = 0
    for _ in range(passes):
        order = rng.permutation(starts)
        stop = len(order)
        if getattr(config, "drop_book_tails", False):
            stop -= stop % config.batch_size
        for i in range(0, stop, config.batch_size):
            yield order[i:i + config.batch_size].tolist()
            emitted += 1
            if config.epochs is None and emitted == config.steps:
                return

