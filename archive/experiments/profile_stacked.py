"""Profile a configurable hierarchy, including its AdamW update, on WikiText."""
import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np
import torch

from experiments.experiment import (ROOT, DEFAULT_GATE_LR_MULTIPLIER, autocast,
                                    make_optimizer, offsets, open_bytes, windows)
from model.hierarchy import HierarchicalModel
from model.pooling import POOLING_METHODS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers-per-scale", type=int, nargs="+", required=True)
    parser.add_argument("--gate-lr-multiplier", type=float, default=DEFAULT_GATE_LR_MULTIPLIER)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--head-dim", type=int, default=32)
    parser.add_argument("--compile", nargs="?", choices=["objective", "full"], const="objective",
                        help="compile the byte objective (default scope) or the full model")
    parser.add_argument("--fullgraph", action=argparse.BooleanOptionalAction, default=False,
                        help="require a single graph within the selected compile scope")
    parser.add_argument("--dynamic", action=argparse.BooleanOptionalAction, default=None,
                        help="force dynamic or static shapes; omit for PyTorch auto-dynamic")
    parser.add_argument("--eager-emission", action="store_true",
                        help="exclude routing and interval packing from whole-model compilation")
    parser.add_argument("--cuda-graph-backbone", action="store_true",
                        help="capture and replay the fixed-shape byte backbone forward and backward")
    parser.add_argument("--coarse-graph-cache", type=int,
                        help="maximum replay shapes per coarse scale (default 2 with byte replay, 0 disables)")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--emission-gate", choices=["linear", "mlp"], default="linear")
    parser.add_argument("--pooling", choices=POOLING_METHODS, default="mean")
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1:
        parser.error("warmup and repeats must be positive")
    if args.coarse_graph_cache is None:
        args.coarse_graph_cache = 2 if args.cuda_graph_backbone and args.compile != "full" else 0
    if args.coarse_graph_cache < 0 or (args.coarse_graph_cache and args.compile == "full"):
        parser.error("coarse graph replay requires a nonnegative cache size and eager or objective-only compilation")
    device = torch.device("cuda")
    torch.manual_seed(1234)
    model = HierarchicalModel(args.layers_per_scale, dim=args.width, head_dim=args.head_dim,
                              emission_gate=args.emission_gate, pooling_factory=POOLING_METHODS[args.pooling]).to(device)
    opt = make_optimizer(model, lr=3e-4, gate_lr_multiplier=args.gate_lr_multiplier)
    if args.eager_emission:
        if args.compile != "full":
            parser.error("--eager-emission applies to --compile full")
        model.disable_emission_compilation()
    graph_kwargs = {}
    capture_s = 0.0
    if args.cuda_graph_backbone:
        from experiments.backbone_graph import capture_byte_backbone
        torch.cuda.synchronize()
        start = perf_counter()
        graph_kwargs["byte_backbone"] = capture_byte_backbone(model, 8, 8192, device)
        torch.cuda.synchronize()
        capture_s = perf_counter() - start
    if args.coarse_graph_cache and len(model.scales) > 1:
        from experiments.backbone_graph import CoarseBackboneGraphs
        graph_kwargs["coarse_backbone"] = CoarseBackboneGraphs(model, max_shapes=args.coarse_graph_cache)
    if args.compile == "objective":
        model.compile_byte_objective(fullgraph=args.fullgraph, dynamic=args.dynamic)
    elif args.compile == "full":
        model = torch.compile(model, fullgraph=args.fullgraph, dynamic=args.dynamic)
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
            out = model(x, group_size=8, **graph_kwargs)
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
    print(json.dumps(dict(**vars(args), capture_s=capture_s, parameters=sum(p.numel() for p in model.parameters()),
                          seconds=times, median=median(times), peak_allocated_GiB=max(allocated),
                          peak_reserved_GiB=max(reserved))), flush=True)


if __name__ == "__main__":
    main()
