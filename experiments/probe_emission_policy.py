"""Gate confidence and counterfactual emission policies on a trained hierarchy.

Evaluates the same validation windows under three policies: the learned sampled
gate, rate-matched random boundaries (Bernoulli at each window's mean gate
probability), and a deterministic 0.5 threshold. Also reports the gate
probability distribution.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.experiment import autocast, book_windows, models, open_bytes, windows


def evaluate(model, config, data, starts, lengths, mode, seed):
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
                result = model(tokens, 8)
                emitted += int(result["actions"][0].sum().item())
                positions += tokens.size(0) * 8 * length
            else:
                if mode == "random":
                    rate = probability.mean()
                    masks = torch.rand_like(probability) < rate
                elif mode == "threshold":
                    masks = probability >= .5
                elif mode == "all_on":
                    masks = torch.ones_like(probability, dtype=torch.bool)
                else:
                    masks = torch.zeros_like(probability, dtype=torch.bool)
                actions = masks.expand(-1, 2, -1).contiguous()
                kwargs = {"ablate_coarse": True} if mode == "ablate" else {}
                if mode == "ablate":
                    actions = (probability >= .5).expand(-1, 2, -1).contiguous()
                result = model(tokens, 2, actions=(actions,), **kwargs)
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
    offsets = book_windows(config.data, config.eval_split, len(data), config.length)
    starts = [start for start, length in offsets.items() if length == config.length]
    rng = np.random.default_rng(args.seed)
    if args.windows and args.windows < len(starts):
        starts = list(rng.choice(starts, size=args.windows, replace=False))
    lengths = [offsets[start] for start in starts]
    name = "-".join(map(str, config.layers_per_scale[0]))
    model = models(config, device)[name]
    model.load_state_dict(torch.load(run / "weights.pt", map_location=device, weights_only=True)[name])
    model.eval()

    report = {}
    for mode in ("learned", "random", "threshold", "all_on", "all_off", "ablate"):
        result = evaluate(model, config, data, starts, lengths, mode, args.seed)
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
