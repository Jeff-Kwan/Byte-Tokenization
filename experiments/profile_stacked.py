"""Profile a configurable hierarchy, including its AdamW update, on WikiText."""
import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np
import torch

from experiments.experiment import ROOT, autocast, offsets, open_bytes, windows
from model.hierarchy import HierarchicalModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers-per-scale", type=int, nargs="+", required=True)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--head-dim", type=int, default=32)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1:
        parser.error("warmup and repeats must be positive")
    device = torch.device("cuda")
    torch.manual_seed(1234)
    model = HierarchicalModel(args.layers_per_scale, dim=args.width, head_dim=args.head_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    if args.compile:
        model = torch.compile(model)
    stream = open_bytes(ROOT / "data/wikitext-103/bytes", "train")
    rng = np.random.default_rng(1234)
    times, allocated, reserved = [], [], []
    for step in range(args.warmup + args.repeats):
        x = windows(stream, offsets(stream, 8192, 8, rng), 8192, device)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        opt.zero_grad(set_to_none=True)
        with autocast(device):
            out = model(x, group_size=8)
        out["loss"].backward()
        opt.step()
        torch.cuda.synchronize()
        seconds = perf_counter() - start
        assert torch.isfinite(out["loss"]).item()
        if step >= args.warmup:
            times.append(seconds)
            allocated.append(torch.cuda.max_memory_allocated()/2**30)
            reserved.append(torch.cuda.max_memory_reserved()/2**30)
        del out
        print(f"step {step+1}: {seconds:.4f}s", flush=True)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    print(json.dumps(dict(**vars(args), parameters=sum(p.numel() for p in model.parameters()),
                          seconds=times, median=median(times), peak_allocated_GiB=max(allocated),
                          peak_reserved_GiB=max(reserved))), flush=True)


if __name__ == "__main__":
    main()
