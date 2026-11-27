"""Measure full hierarchy forward and backward on WikiText with fixed weights."""
import argparse
import json
from statistics import median
import time

import numpy as np
import torch

from experiments.experiment import ROOT, autocast, offsets, open_bytes, windows
from model.hierarchy import HierarchicalModel


def synchronized_time():
    torch.cuda.synchronize()
    return time.perf_counter()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=8192)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    device = torch.device("cuda")
    data = open_bytes(ROOT / "data/wikitext-103/bytes", "train")
    if not 1 <= args.length <= len(data) or args.repeats < 1:
        parser.error("length must fit the training stream and repeats must be positive")
    starts = offsets(data, args.length, args.repeats + 1, np.random.default_rng(args.seed))
    torch.manual_seed(args.seed)
    model = HierarchicalModel(64, 32).to(device).train()
    records = []
    # The first full-length iteration warms both passes. Every call samples
    # fresh on-policy trajectories and uses a seeded WikiText window.
    for index, offset in enumerate(starts):
        model.zero_grad(set_to_none=True)
        tokens = windows(data, [offset], args.length, device)
        torch.cuda.reset_peak_memory_stats()
        start = synchronized_time()
        with autocast(device):
            result = model(tokens, group_size=8)
        middle = synchronized_time()
        result["loss"].backward()
        end = synchronized_time()
        if index:
            records.append(dict(offset=offset, forward_s=middle - start, backward_s=end - middle,
                                total_s=end - start, peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                                emission_rate=result["actions"].float().mean().item(),
                                loss=result["loss"].item()))
        del result
    if not all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()):
        raise RuntimeError("missing or nonfinite parameter gradient")
    total = median(row["total_s"] for row in records)
    print(json.dumps(dict(**vars(args), gpu=torch.cuda.get_device_name(), amp_dtype="bfloat16",
                          group_size=8, width=64, head_dim=32, batch_size=1,
                          median_forward_s=median(row["forward_s"] for row in records),
                          median_backward_s=median(row["backward_s"] for row in records),
                          median_total_s=total, peak_allocated_mib=max(row["peak_allocated_mib"] for row in records),
                          raw_bytes_per_s=args.length / total, trajectory_bytes_per_s=8 * args.length / total,
                          measurements=records), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
