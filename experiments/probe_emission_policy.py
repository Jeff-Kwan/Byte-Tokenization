"""Gate confidence and counterfactual emission policies on a trained hierarchy.

Evaluates the same validation windows under six policies: the learned sampled
gate, rate-matched random boundaries (Bernoulli at each window's mean gate
probability), a deterministic 0.5 threshold, all-emit, no-emit, and the
threshold policy with the coarse context ablated. The gate probability
distribution is reported with each result.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.experiment import autocast, book_windows, models, open_bytes, windows


POLICIES = ("learned", "random", "threshold", "all_on", "all_off", "ablate")


def evaluate(model, data, starts, lengths, mode, seed, group_size=3):
    """Byte loss under one emission policy, accumulated over validation windows."""
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    total_nll = 0.0
    total_bytes = 0
    emitted = 0
    positions = 0
    probabilities = []
    for start, length in zip(starts, lengths):
        tokens = windows(data, [start], length, device)
        with torch.no_grad(), autocast(device):
            hidden = model.stages[0](model.embedding(tokens))
            probability = model.gates[0](hidden[:, None]).squeeze(-1).float().sigmoid()
            probabilities.append(probability.cpu().flatten())
            if mode == "learned":
                # Replay explicitly sampled masks so this seed controls the
                # policy independently of model initialization/global RNG use.
                actions = torch.rand((tokens.size(0), group_size, length),
                                     device=device, dtype=probability.dtype, generator=rng) < probability
                result = model(tokens, group_size, actions=(actions,))
                emitted += int(result["actions"][0].sum().item())
                positions += tokens.size(0) * group_size * length
            else:
                if mode == "random":
                    masks = torch.rand(probability.shape, device=device,
                                       dtype=probability.dtype, generator=rng) < probability.mean()
                elif mode in ("threshold", "ablate"):
                    masks = probability >= .5
                elif mode == "all_on":
                    masks = torch.ones_like(probability, dtype=torch.bool)
                else:
                    masks = torch.zeros_like(probability, dtype=torch.bool)
                actions = masks.expand(-1, 2, -1).contiguous()
                result = model(tokens, 2, actions=(actions,), ablate_coarse=mode == "ablate")
                emitted += int(actions[:, 0].sum().item())
                positions += tokens.size(0) * length
            total_nll += result["byte_loss"].item() * tokens.numel()
            total_bytes += tokens.numel()
    return dict(mode=mode, ppl=float(np.exp(total_nll / total_bytes)), nll=total_nll / total_bytes,
                bytes=total_bytes, emission_rate=emitted / positions,
                probabilities=torch.cat(probabilities))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--windows", type=int, help="sample this many validation windows (default all)")
    args = p.parse_args()
    run = Path(args.run)
    config = argparse.Namespace(**json.loads((run / "config.json").read_text()))
    config.compile = False
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    data = open_bytes(config.data, config.eval_split)
    if getattr(config, "within_book", False):
        offsets = book_windows(config.data, config.eval_split, len(data), config.length)
        starts = [start for start, length in offsets.items() if length == config.length]
    else:
        starts = list(range(0, len(data) - config.length + 1, config.length))
    if not starts or (args.windows is not None and args.windows < 1):
        raise ValueError("positive windows and at least one full validation window are required")
    rng = np.random.default_rng(args.seed)
    if args.windows and args.windows < len(starts):
        starts = list(rng.choice(starts, size=args.windows, replace=False))
    lengths = [config.length] * len(starts)
    name = "-".join(map(str, config.layers_per_scale[0]))
    model = models(config, device)[name]
    model.load_state_dict(torch.load(run / "weights.pt", map_location=device, weights_only=True)[name])
    model.eval()

    report = {}
    for mode in POLICIES:
        result = evaluate(model, data, starts, lengths, mode, args.seed, config.group_size)
        probs = result.pop("probabilities")
        result["gate"] = dict(
            mean=float(probs.mean()), std=float(probs.std()),
            q10=float(probs.quantile(.1)), q50=float(probs.quantile(.5)), q90=float(probs.quantile(.9)),
            above_0p5=float((probs >= .5).float().mean()), above_0p9=float((probs >= .9).float().mean()),
            below_0p1=float((probs <= .1).float().mean()),
        )
        report[mode] = result
        print(json.dumps(result), flush=True)
    (run / "emission-policy-probe.json").write_text(json.dumps(report, indent=2))
    for mode, result in report.items():
        print(f"{mode:10s} PPL {result['ppl']:.4f}  emission {result['emission_rate']:.4f}")


if __name__ == "__main__":
    main()
