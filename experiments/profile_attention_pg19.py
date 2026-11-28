"""One optimizer step of the attention model on PG19-shaped workloads.

Architecture matches the WikiText SWA model (attention blocks, FiLM merge);
defaults follow the canonical attention configuration (p0 0.25, decay 0.999,
sign-aware efficiency modulation) with doubled depths. Measures full-batch versus window-microbatch
execution, sampled versus 100% emission, and reports out-of-memory failures
instead of working around them. Workloads use random tokens at the requested
shapes; this measures execution, not data quality. Run each configuration in a
fresh process.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from experiments.backbone_graph import AttentionBackboneGraphs
from experiments.microbatch import backward_microbatch
from model.attention_hierarchy import AttentionHierarchy


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layout", choices=["baseline", "hierarchy"], required=True)
    p.add_argument("--layers", type=int, nargs="+", default=None,
                   help="blocks per scale; defaults 4 for baseline and 2 2 for hierarchy")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--length", type=int, default=32768)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--microbatch", type=int, default=None,
                   help="windows per forward/backward; default is the full batch")
    p.add_argument("--emission", choices=["sampled", "full"], default="sampled")
    p.add_argument("--init-emit-prob", type=float, default=.25)
    p.add_argument("--routing-decay", type=float, default=.999)
    p.add_argument("--efficiency-normalization", choices=["mean", "mass", "sign-mass"], default="sign-mass")
    p.add_argument("--efficiency-temperature", type=float, default=4.)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--head-dim", type=int, default=32)
    p.add_argument("--window", type=int, default=128)
    p.add_argument("--mlp-ratio", type=int, default=4)
    p.add_argument("--scale-integration", choices=["film", "concat"], default="film")
    p.add_argument("--replay", action="store_true", help="replay captured attention stages")
    p.add_argument("--no-compile", action="store_true", help="skip readout/loss compilation")
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--output", default="runs/profile-attention-pg19")
    p.add_argument("--dry-run", action="store_true", help="print the configuration and exit without CUDA")
    args = p.parse_args()
    layers = args.layers or ([4] if args.layout == "baseline" else [2, 2])
    if args.layout == "baseline" and len(layers) != 1:
        p.error("a baseline has one scale")
    if args.layout == "hierarchy" and len(layers) != 2:
        p.error("a hierarchy here has a fine and a coarse scale")
    if args.layout == "hierarchy" and args.group_size < 2:
        p.error("hierarchy sampling requires group size at least two")
    if args.microbatch is not None and not 1 <= args.microbatch <= args.batch_size:
        p.error("microbatch must be between one and the batch size")
    args.layers = layers
    args.microbatch = args.microbatch or args.batch_size
    return args


def main():
    args = parse_args()
    settings = dict(vars(args))
    if args.dry_run:
        settings["model"] = dict(depths=args.layers, dim=args.width, heads=args.width // args.head_dim,
                                 window=args.window, mlp_ratio=args.mlp_ratio,
                                 scale_integration=args.scale_integration,
                                 init_emit_prob=args.init_emit_prob, routing_decay=args.routing_decay,
                                 count_standardized_advantage=True,
                                 efficiency_normalization=args.efficiency_normalization,
                                 efficiency_temperature=args.efficiency_temperature,
                                 lambda_count_advantage=0.)
        print(json.dumps(settings, indent=2))
        return

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    hierarchy = args.layout == "hierarchy"
    model = AttentionHierarchy(
        args.layers, dim=args.width, heads=args.width // args.head_dim, window=args.window,
        mlp_ratio=args.mlp_ratio, scale_integration=args.scale_integration,
        init_emit_prob=args.init_emit_prob, routing_decay=args.routing_decay,
        count_standardized_advantage=True, efficiency_normalization=args.efficiency_normalization,
        efficiency_temperature=args.efficiency_temperature, lambda_count_advantage=0.).to(device)
    if not args.no_compile:
        model.compile_byte_objective()
    model.train()
    graphs = AttentionBackboneGraphs(model, 2) if args.replay else None
    # LR zero keeps the sampled workload identical across warmup and timing.
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.)
    tokens = torch.randint(256, (args.batch_size, args.length), device=device)
    actions = None
    if hierarchy:
        probability = 1. if args.emission == "full" else args.init_emit_prob
        actions = (torch.rand(args.batch_size, args.group_size, args.length, device=device) < probability,)

    def step():
        optimizer.zero_grad(set_to_none=True)
        result = None
        for start in range(0, args.batch_size, args.microbatch):
            end = min(start + args.microbatch, args.batch_size)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(tokens[start:end], args.group_size,
                               actions=(actions[0][start:end],) if hierarchy else None,
                               stage_backbone=graphs)
            backward_microbatch(result["loss"], model, weight=(end - start) / args.batch_size,
                                more_microbatches=end < args.batch_size)
        optimizer.step()
        return result

    total_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
    result = dict(dataset="pg19-shapes", layout=args.layout, layers=args.layers,
                  batch=args.batch_size, length=args.length, group=args.group_size if hierarchy else 1,
                  microbatch=args.microbatch, emission=args.emission, replay=args.replay,
                  width=args.width, head_dim=args.head_dim, window=args.window,
                  efficiency_normalization=args.efficiency_normalization,
                  init_emit_prob=args.init_emit_prob, routing_decay=args.routing_decay,
                  device_gib=total_gib, torch=torch.__version__, gpu=torch.cuda.get_device_name(0))
    try:
        started = time.perf_counter()
        for _ in range(args.warmup):
            step()
        torch.cuda.synchronize()
        result["warmup_seconds"] = time.perf_counter() - started
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        timings = []
        for _ in range(args.steps):
            torch.cuda.synchronize()
            begin = time.perf_counter()
            last = step()
            torch.cuda.synchronize()
            timings.append((time.perf_counter() - begin) * 1e3)
        result.update(ms=statistics.median(timings), min_ms=min(timings), max_ms=max(timings),
                      gib_per_second=args.batch_size * args.length * 2 / 1e9 / (statistics.median(timings) / 1e3),
                      peak_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30,
                      peak_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
                      free_GiB=torch.cuda.mem_get_info()[0] / 2**30,
                      loss=float(last["loss"].detach()),
                      graph_counts=[len(g) for g in graphs._graphs] if graphs else [])
    except (torch.OutOfMemoryError, RuntimeError) as error:
        if "out of memory" not in str(error).lower():
            raise
        result.update(error="OOM", detail=str(error).splitlines()[0],
                      peak_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30,
                      peak_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{args.layout}-micro{args.microbatch}-{args.emission}-replay{int(args.replay)}"
    (out / f"{name}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
