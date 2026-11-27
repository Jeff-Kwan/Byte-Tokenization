"""Train and compare byte predictors on matched WikiText windows."""
import argparse
from collections import Counter
from contextlib import nullcontext
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model.gdn import make_byte_model
from model.hierarchy import HierarchicalModel, StackedHierarchy


ROOT = Path(__file__).resolve().parents[1]


def open_bytes(data, split):
    return np.memmap(Path(data) / f"{split}.bin", dtype=np.uint8, mode="r")


def offsets(stream, length, count, rng):
    if len(stream) < length:
        raise ValueError(f"requested {length} bytes from a {len(stream)}-byte split")
    return rng.integers(0, len(stream) - length + 1, size=count).tolist()


def windows(stream, starts, length, device):
    batch = np.stack([stream[start:start + length] for start in starts])
    return torch.from_numpy(batch).to(device=device, dtype=torch.long)


def training_batches(config, stream, rng):
    if config.epochs is None:
        for _ in range(config.steps):
            yield offsets(stream, config.length, config.batch_size, rng)
        return
    starts = np.arange(0, len(stream), config.length)
    for _ in range(config.epochs):
        order = rng.permutation(starts)
        for i in range(0, len(order), config.batch_size):
            yield order[i:i + config.batch_size].tolist()


def cosine_lr(step, steps, peak):
    progress = (step - 1) / max(steps - 1, 1)
    return peak * (1 + math.cos(math.pi * progress)) / 2


def autocast(device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def models(config, device):
    depth = getattr(config, "baseline_layers", 3)
    taps = getattr(config, "residual_taps", None)
    baseline = make_byte_model(config.width, config.head_dim, depth, taps).to(device)
    if getattr(config, "model", "both") == "baseline":
        return baseline, {}
    if config.model == "all":
        return baseline, {layout: StackedHierarchy(config.width, config.head_dim, layout).to(device)
                          for layout in ("3-3", "2-2-2")}
    layout = getattr(config, "hierarchy_layout", "1-2")
    hierarchy = (HierarchicalModel(config.width, config.head_dim) if layout == "1-2"
                 else StackedHierarchy(config.width, config.head_dim, layout)).to(device)
    return baseline, {"hierarchy": hierarchy}


def baseline_loss(baseline, tokens):
    # Native logits at t predict byte t+1. Charge a uniform prior for the
    # first byte, where the byte-only LM has no preceding input or BOS token.
    logits = baseline(input_ids=tokens).logits
    cost = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                           tokens[:, 1:].reshape(-1), reduction="sum")
    return (cost + tokens.size(0) * math.log(256)) / tokens.numel()


def emitted_lengths(actions):
    """Length of each completed token, excluding the unfinished suffix."""
    lengths = Counter()
    for row in actions.detach().reshape(-1, actions.shape[-1]).cpu().numpy():
        ends = np.flatnonzero(row) + 1
        lengths.update(np.diff(ends, prepend=0).tolist())
    return lengths


def boundary_example(tokens, actions, limit=120):
    # repr keeps splits within a multi-byte character visible and unambiguous.
    raw = bytes(tokens[0, :limit].tolist())
    cuts = np.flatnonzero(actions[0, 0, :limit].cpu().numpy()) + 1
    groups = []
    start = 0
    for end in cuts:
        groups.append(repr(raw[start:end]))
        start = end
    if start < len(raw):
        groups.append(repr(raw[start:]) + " (open)")
    return " | ".join(groups)


def route_metrics(result):
    return {
        "coarse_l1": result["coarse_loss"].item(),
        "emission_probability": result["probabilities"].detach().float().mean().item(),
        "emission_frequency": result["actions"].float().mean().item(),
    }


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


@torch.no_grad()
def baseline_metrics(config, baseline, stream, starts, device):
    baseline.eval()
    costs = []
    with autocast(device):
        for start in starts:
            tokens = windows(stream, [start], config.length, device)
            costs.append(baseline_loss(baseline, tokens).item() * tokens.numel())
    nll = sum(costs) / sum(min(config.length, len(stream) - start) for start in starts)
    return {"byte_nll": nll, "byte_perplexity": math.exp(nll)}


@torch.no_grad()
def initial_routes(config, baseline, hierarchy, stream, starts, device):
    baseline.eval()
    hierarchy.eval()
    masks = []
    upper_masks = []
    initial = Counter()
    for start in starts:
        tokens = windows(stream, [start], config.length, device)
        with autocast(device):
            baseline_nll = baseline_loss(baseline, tokens)
            result = hierarchy(tokens, config.group_size)
        values = {"baseline_byte_nll": baseline_nll.item(),
                        "hierarchical_byte_nll": result["byte_loss"].item(),
                        **route_metrics(result)}
        for key, value in values.items():
            initial[key] += value * (1 if key == "coarse_l1" else tokens.numel())
        if "upper_actions" in result:
            upper_masks.append(F.pad(result["upper_actions"].cpu(), (0, config.length - tokens.size(1))))
        masks.append(F.pad(result["actions"].cpu(), (0, config.length - tokens.size(1))))
    byte_count = sum(min(config.length, len(stream) - start) for start in starts)
    metrics = {k: v / (len(starts) if k == "coarse_l1" else byte_count) for k, v in initial.items()}
    metrics["baseline_byte_ppl"] = math.exp(metrics["baseline_byte_nll"])
    metrics["hierarchical_byte_ppl"] = math.exp(metrics["hierarchical_byte_nll"])
    reference = {"starts": starts, "actions": torch.cat(masks), "metrics": metrics}
    if upper_masks:
        reference["upper_actions"] = torch.cat(upper_masks)
    return reference


@torch.no_grad()
def evaluate(config, baseline, hierarchy, reference, device):
    baseline.eval()
    stream = open_bytes(config.data, config.eval_split)
    byte_count = sum(min(config.length, len(stream) - i) for i in reference["starts"])
    if hierarchy is None:
        metrics = baseline_metrics(config, baseline, stream, reference["starts"], device)
        return {"split": config.eval_split, "windows": len(reference["starts"]),
                "bytes_scored": byte_count, "window_length": config.length, "bytes_per_window": config.length, "at_initialization": reference["metrics"],
                "models": {"baseline": metrics}}
    hierarchy.eval()
    # Reset routing RNG for repeatable learned masks. Shuffling uses its own RNG.
    torch.manual_seed(config.seed + 3)
    shuffle = torch.Generator().manual_seed(config.seed + 4)
    totals = {}
    length_counts = Counter()
    examples = []
    for i, start in enumerate(reference["starts"]):
        tokens = windows(stream, [start], config.length, device)
        with autocast(device):
            base = baseline_loss(baseline, tokens)
            learned = hierarchy(tokens, config.group_size)
            actions = learned["actions"]
            # Preserve each trajectory's count of decisions that affect future bytes.
            randomized = actions.clone()
            order = torch.rand(actions[..., :-1].shape, generator=shuffle).argsort(-1)
            randomized[..., :-1] = actions[..., :-1].gather(-1, order.to(device))
            results = {"baseline": {"byte_nll": base.item()}}

            def summarize(out):
                return {"byte_nll": out["byte_loss"].item(), **route_metrics(out)}

            results["learned"] = summarize(learned)
            controls = [
                ("initialization_routes", reference["actions"][i:i + 1, :, :tokens.size(1)].to(device), False),
                ("randomized_routes", randomized, False),
                ("zero_coarse_prediction", actions, True),
            ]
            upper_controls = {}
            if "upper_actions" in learned:
                upper = learned["upper_actions"]
                permuted = upper.clone()
                permuted[..., :-1] = upper[..., :-1].gather(-1, order.to(device))
                upper_controls = {
                    "initialization_routes": reference["upper_actions"][i:i + 1, :, :tokens.size(1)].to(device),
                    "randomized_routes": permuted, "zero_coarse_prediction": upper,
                }
            for name, mask, ablate in controls:
                kwargs = {"upper_actions": upper_controls[name]} if upper_controls else {}
                out = hierarchy(tokens, config.group_size, actions=mask, ablate_coarse=ablate, **kwargs)
                results[name] = summarize(out)
        for name, metrics in results.items():
            total = totals.setdefault(name, Counter())
            for key, value in metrics.items():
                total[key] += value * (1 if key == "coarse_l1" else tokens.numel())
        length_counts.update(emitted_lengths(actions))
        if i < 3:
            examples.append({"offset": start, "learned": boundary_example(tokens, actions),
                             "randomized": boundary_example(tokens, randomized)})
    for name, metrics in totals.items():
        totals[name] = {k: v / (len(reference["starts"]) if k == "coarse_l1" else byte_count) for k, v in metrics.items()}
        totals[name]["byte_perplexity"] = math.exp(totals[name]["byte_nll"])
    fixed_route_l1 = {
        "at_initialization": reference["metrics"]["coarse_l1"],
        "after_training": totals["initialization_routes"]["coarse_l1"],
    }
    return {"split": config.eval_split, "windows": len(reference["starts"]),
            "coarse_l1_on_initial_routes": fixed_route_l1,
            "bytes_scored": byte_count, "window_length": config.length, "bytes_per_window": config.length, "at_initialization": reference["metrics"],
            "models": totals,
            "learned_token_length_counts": dict(sorted(length_counts.items())),
            "boundary_examples": examples}


def evaluate_models(config, baseline, hierarchies, reference, device):
    if getattr(config, "model", "both") != "all":
        return evaluate(config, baseline, hierarchies.get("hierarchy"), reference, device)
    comparisons = {name: evaluate(config, baseline, model, reference[name], device)
                   for name, model in hierarchies.items()}
    first = next(iter(comparisons.values()))
    return {"split": first["split"], "windows": first["windows"], "bytes_scored": first["bytes_scored"],
            "models": {"baseline": first["models"]["baseline"],
                       **{name: report["models"]["learned"] for name, report in comparisons.items()}},
            "comparisons": comparisons}


def train(config, out, device):
    for field in ("steps", "length", "batch_size", "eval_windows", "log_every", "head_dim", "width"):
        if getattr(config, field) < 1:
            raise ValueError(f"{field} must be positive")
    if (config.model != "baseline" and config.group_size < 2) or config.width % config.head_dim:
        raise ValueError("need group_size >= 2 and width divisible by head_dim")
    train_bytes = open_bytes(config.data, "train")
    if config.epochs is not None:
        if config.epochs < 1:
            raise ValueError("epochs must be positive")
        per_epoch = math.ceil(math.ceil(len(train_bytes) / config.length) / config.batch_size)
        config.steps = per_epoch * config.epochs
    out.mkdir(parents=True, exist_ok=True)
    filenames = ("config.json", "initial_routes.pt", "heldout.pt", "weights.pt", "training.jsonl", "evaluation.json")
    existing = [name for name in filenames if (out / name).exists()]
    if existing:
        raise FileExistsError(f"run artifacts already exist in {out}: {', '.join(existing)}")
    # Reserve the output for this run before computing initialization trajectories.
    with (out / "config.json").open("x") as file:
        json.dump(vars(config), file, indent=2)
        file.write("\n")
    torch.manual_seed(config.seed)
    baseline, hierarchies = models(config, device)
    opts = [torch.optim.AdamW(model.parameters(), lr=config.lr)
            for model in (baseline, *hierarchies.values())]
    heldout = open_bytes(config.data, config.eval_split)
    starts = (list(range(0, len(heldout), config.length)) if config.full_validation else
              offsets(heldout, config.length, config.eval_windows, np.random.default_rng(config.seed + 1)))
    if not hierarchies:
        initial = baseline_metrics(config, baseline, heldout, starts, device)
        reference = {"starts": starts, "metrics": {"baseline_byte_nll": initial["byte_nll"],
                                                   "baseline_byte_ppl": initial["byte_perplexity"]}}
        torch.save(reference, out / "heldout.pt")
    else:
        refs = {name: initial_routes(config, baseline, model, heldout, starts, device)
                for name, model in hierarchies.items()}
        reference = refs if config.model == "all" else refs["hierarchy"]
        torch.save(reference, out / "initial_routes.pt")
        for model in hierarchies.values():
            model.train()
    # Training windows and Bernoulli draws have separate random streams.
    rng = np.random.default_rng(config.seed)
    torch.manual_seed(config.seed + 2)
    baseline.train()
    with (out / "training.jsonl").open("w") as log:
        for step, batch in enumerate(training_batches(config, train_bytes, rng), 1):
            lr = cosine_lr(step, config.steps, config.lr) if config.cosine else config.lr
            for opt in opts:
                opt.zero_grad(set_to_none=True)
                for group in opt.param_groups:
                    group["lr"] = lr
            # The short final corpus window shares its batch's optimizer update.
            # Group equal lengths so that padding never enters either objective.
            by_length = {}
            for start in batch:
                by_length.setdefault(min(config.length, len(train_bytes) - start), []).append(start)
            logging = step == 1 or step == config.steps or step % config.log_every == 0
            stats = Counter()
            route_stats = {name: Counter() for name in hierarchies}
            lengths = {name: Counter() for name in hierarchies}
            for length, starts in by_length.items():
                tokens = windows(train_bytes, starts, length, device)
                weight = len(starts) / len(batch)
                with autocast(device):
                    base = baseline_loss(baseline, tokens)
                (weight * base).backward()
                if logging:
                    stats["base_nll"] += weight * base.item()
                for name, hierarchy in hierarchies.items():
                    with autocast(device):
                        result = hierarchy(tokens, config.group_size)
                    (weight * result["loss"]).backward()
                    if logging:
                        route_stats[name]["hier_nll"] += weight * result["byte_loss"].item()
                        route_stats[name]["route_surrogate"] += weight * result["route_loss"].item()
                        for key, value in route_metrics(result).items():
                            route_stats[name][key] += weight * value
                        lengths[name].update(emitted_lengths(result["actions"]))
                    del result
            for opt in opts:
                opt.step()
            if logging:
                entry = {"step": step, "lr": lr, "baseline_byte_ppl": math.exp(stats.pop("base_nll"))}
                for name, metrics in route_stats.items():
                    details = dict(hierarchical_byte_ppl=math.exp(metrics.pop("hier_nll")), **metrics,
                                   token_length_counts=dict(sorted(lengths[name].items())))
                    if config.model == "all":
                        entry[name] = details
                    else:
                        entry.update(details)
                row = json.dumps(entry, allow_nan=False)
                print(row, flush=True)
                log.write(row + "\n")
                log.flush()
            if config.epochs and step % per_epoch == 0 and step < config.steps:
                epoch = step // per_epoch
                with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.type == "cuda" else []):
                    report = evaluate_models(config, baseline, hierarchies, reference, device)
                save_json(out / f"evaluation-epoch-{epoch}.json", report)
                baseline.train()
                for model in hierarchies.values():
                    model.train()
    weights = {"baseline": baseline.state_dict()}
    weights.update({name: model.state_dict() for name, model in hierarchies.items()})
    torch.save(weights, out / "weights.pt")
    return evaluate_models(config, baseline, hierarchies, reference, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="train on WikiText and evaluate on matched windows")
    evaluation = commands.add_parser("evaluate", help="repeat evaluation from saved weights and routes")
    for command in (training, evaluation):
        command.add_argument("--output", required=True, help="directory for weights, routes and metrics")
        command.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    training.add_argument("--model", choices=["baseline", "both", "all"], default="baseline")
    training.add_argument("--data", default=str(ROOT / "data/wikitext-103/bytes"))
    training.add_argument("--eval-split", choices=["validation", "test"], default="validation")
    training.add_argument("--length", type=int, default=8192)
    training.add_argument("--group-size", type=int, default=8)
    duration = training.add_mutually_exclusive_group()
    duration.add_argument("--steps", type=int, default=1000)
    duration.add_argument("--epochs", type=int, help="shuffle nonoverlapping windows once per epoch")
    training.add_argument("--cosine", action="store_true", help="decay LR from --lr to zero over the full run")
    training.add_argument("--full-validation", action="store_true", help="score every held-out byte once")
    training.add_argument("--batch-size", type=int, default=1, help="independent byte windows per step")
    training.add_argument("--hierarchy-layout", choices=["1-2", "3-3", "2-2-2"], default="1-2")
    training.add_argument("--width", type=int)
    training.add_argument("--baseline-layers", type=int)
    training.add_argument("--residual-taps", type=int, nargs="+", help="use pre-norm residual GDN blocks and read these layers")
    training.add_argument("--head-dim", type=int, default=32)
    training.add_argument("--eval-windows", type=int, default=4)
    training.add_argument("--log-every", type=int, default=10)
    training.add_argument("--lr", type=float, default=3e-4)
    training.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    out = Path(args.output)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    if device.type != "cuda":
        parser.error("The vendored Gated DeltaNet kernels require CUDA on this instance.")
    if args.command == "train":
        args.block_type = "fla_413ad2c_gated_deltanet"
        if args.model == "all":
            args.hierarchy_layout = "3-3,2-2-2"
        if args.width is None:
            args.width = 64 if args.model != "all" and args.hierarchy_layout == "1-2" else 128
        if args.baseline_layers is None:
            args.baseline_layers = 3 if args.model != "all" and args.hierarchy_layout == "1-2" else 6
        if args.residual_taps is None:
            args.residual_taps = [args.baseline_layers]
        args.data = str(Path(args.data).resolve())
        report = train(args, out, device)
    else:
        config = argparse.Namespace(**json.loads((out / "config.json").read_text()))
        if getattr(config, "block_type", None) != "fla_413ad2c_gated_deltanet":
            raise ValueError("This checkpoint predates the upstream Gated DeltaNet port")
        baseline, hierarchies = models(config, device)
        weights = torch.load(out / "weights.pt", map_location=device, weights_only=True)
        baseline.load_state_dict(weights["baseline"])
        for name, model in hierarchies.items():
            model.load_state_dict(weights[name])
        saved_reference = "heldout.pt" if not hierarchies else "initial_routes.pt"
        reference = torch.load(out / saved_reference, map_location="cpu", weights_only=True)
        report = evaluate_models(config, baseline, hierarchies, reference, device)
    save_json(out / "evaluation.json", report)
    print(json.dumps({key: entry["byte_perplexity"] for key, entry in report["models"].items()}))


if __name__ == "__main__":
    main()
