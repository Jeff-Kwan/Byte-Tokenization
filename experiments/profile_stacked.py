"""Profile a six-layer hierarchy, including its AdamW update, on WikiText."""
import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np
import torch

from experiments.experiment import ROOT, autocast, offsets, open_bytes, windows
from model.hierarchy import StackedHierarchy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", choices=["3-3", "2-2-2"])
    args = parser.parse_args()
    device = torch.device("cuda")
    torch.manual_seed(1234)
    model = StackedHierarchy(layout=args.layout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    stream = open_bytes(ROOT / "data/wikitext-103/bytes", "train")
    rng = np.random.default_rng(1234)
    times, allocated, reserved = [], [], []
    for step in range(7):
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
        if step >= 2:
            times.append(seconds)
            allocated.append(torch.cuda.max_memory_allocated()/2**30)
            reserved.append(torch.cuda.max_memory_reserved()/2**30)
        del out
        print(f"step {step+1}: {seconds:.4f}s", flush=True)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    print(json.dumps(dict(layout=args.layout, parameters=sum(p.numel() for p in model.parameters()),
                          seconds=times, median=median(times), peak_allocated_GiB=max(allocated),
                          peak_reserved_GiB=max(reserved))), flush=True)


if __name__ == "__main__":
    main()
