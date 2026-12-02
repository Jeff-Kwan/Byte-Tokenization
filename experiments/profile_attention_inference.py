"""Inference throughput: prefill and naive autoregressive byte generation.

Compares the trained PG19 baseline and hierarchy on validation windows. The
hierarchy uses its deterministic 0.5 threshold. Generation recomputes the whole
prefix for every byte (no KV cache), so its bytes/s is a recompute-decoding
measurement, not a cached-decoding one.
"""
from execution import memory_metrics

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.experiment import autocast, book_windows, models, open_bytes, windows


def load(run, device):
    config = argparse.Namespace(**json.loads((run / "config.json").read_text()))
    name = "-".join(map(str, config.layers_per_scale[0]))
    model = models(config, device)[name]
    model.load_state_dict(torch.load(run / "weights.pt", map_location=device, weights_only=True)[name])
    model.eval()
    return config, model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", default="runs/pg19-2ep/baseline-4")
    p.add_argument("--hierarchy", default="runs/pg19-t8/hier-2-2-uniform-t8")
    p.add_argument("--length", type=int, default=32768)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--prefix", type=int, default=1024)
    p.add_argument("--generate", type=int, default=16)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--output", default="runs/profile-inference")
    args = p.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    data = open_bytes("data/pg19/bytes", "validation")
    offsets = book_windows("data/pg19/bytes", "validation", len(data), args.length)
    starts = [s for s, length in offsets.items() if length == args.length]
    rng = np.random.default_rng(args.seed)
    batch_starts = list(rng.choice(starts, size=args.batch, replace=False))
    prompt_start = int(rng.choice(starts))

    report = {}
    for label, run in (("baseline", Path(args.baseline)), ("hierarchy", Path(args.hierarchy))):
        config, model = load(run, device)
        tokens = windows(data, batch_starts, args.length, device)
        threshold = .5 if getattr(model, "gates", ()) else None

        def forward(x):
            with torch.no_grad(), autocast(device):
                return model(x, 1, threshold=threshold) if threshold is not None else model(x, 1)

        for _ in range(2):
            forward(tokens)
        torch.cuda.synchronize()
        memory_metrics.reset_peak_memory_stats()
        times = []
        for _ in range(5):
            torch.cuda.synchronize()
            begin = time.perf_counter()
            forward(tokens)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - begin)
        median = statistics.median(times)
        prefill = dict(ms=median * 1e3, batch=args.batch, length=args.length,
                       bytes_per_second=args.batch * args.length / median,
                       peak_reserved_GiB=memory_metrics.max_memory_reserved() / 2**30)

        prompt = windows(data, [prompt_start], args.prefix, device)
        forward(prompt)
        torch.cuda.synchronize()
        def generate(bucket):
            current = prompt
            steps = []
            begin = time.perf_counter()
            with torch.no_grad(), autocast(device):
                for _ in range(args.generate):
                    length = current.size(1)
                    padded = F.pad(current, (0, (-length) % bucket)) if bucket else current
                    torch.cuda.synchronize()
                    step_begin = time.perf_counter()
                    result = (model(padded, 1, threshold=threshold) if threshold is not None
                              else model(padded, 1))
                    following = result["logits"][0, 0, length - 1].argmax()
                    current = torch.cat((current, following.reshape(1, 1)), dim=1)
                    torch.cuda.synchronize()
                    steps.append(time.perf_counter() - step_begin)
            elapsed = time.perf_counter() - begin
            return dict(bytes=args.generate, prefix=args.prefix,
                        bytes_per_second=args.generate / elapsed,
                        ms_per_byte=statistics.median(steps) * 1e3,
                        first_byte_ms=steps[0] * 1e3, last_byte_ms=steps[-1] * 1e3)

        generation = generate(0)
        generation_bucketed = generate(128)

        report[label] = dict(run=str(run), prefill=prefill, generation=generation,
                             generation_bucketed=generation_bucketed)
        print(label, json.dumps(dict(prefill=prefill, generation=generation, generation_bucketed=generation_bucketed)), flush=True)
        del model
        torch.cuda.empty_cache()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "inference.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
