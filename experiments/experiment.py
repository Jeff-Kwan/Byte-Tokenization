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

from experiments.backbone_graph import CoarseBackboneGraphs, capture_byte_backbone
from model.gdn import make_tap_model
from model.hierarchy import HierarchicalModel
from model.pooling import POOLING_METHODS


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
    models_by_name = {}
    compile_objective = getattr(config, "compile", False)
    if config.residual_taps is not None:
        if compile_objective:
            raise ValueError("--compile supports the shared byte objective; --residual-taps uses a separate readout")
        if any(not math.isfinite(w) or w < 0 for w in
               (config.lambda_byte, config.lambda_coarse, config.lambda_route)):
            raise ValueError("loss weights must be finite and nonnegative")
        if len(config.layers_per_scale) != 1 or len(config.layers_per_scale[0]) != 1:
            raise ValueError("--residual-taps requires a single one-scale model")
        depth, = config.layers_per_scale[0]
        name = f"{depth}-taps-" + "-".join(map(str, config.residual_taps))
        model = make_tap_model(config.width, config.head_dim, depth, config.residual_taps)
        return {name: model.to(device)}
    for layers in config.layers_per_scale:
        if not layers or min(layers) < 1:
            raise ValueError("each scale must have positive depth")
        name = "-".join(map(str, layers))
        if name in models_by_name:
            raise ValueError(f"duplicate model specification {name}")
        model = HierarchicalModel(
            layers, dim=config.width, head_dim=config.head_dim, lambda_byte=config.lambda_byte,
            coarse_objective=getattr(config, "coarse_objective", "l1"),
            readout_pooling=getattr(config, "readout_pooling", "concat"),
            pooling_factory=POOLING_METHODS[getattr(config, "pooling", "mean")],
            routing_decay=getattr(config, "routing_decay", 1.0),
            lambda_coarse=config.lambda_coarse, lambda_route=config.lambda_route,
        ).to(device)
        if compile_objective:
            model.compile_byte_objective()
        models_by_name[name] = model
    return models_by_name


def score(model, tokens, config, **kwargs):
    if config.residual_taps is None:
        return model(tokens, config.group_size, **kwargs)
    # The skip-readout control also pays the uniform first-byte prior.
    logits = model(input_ids=tokens).logits
    nll = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                          tokens[:, 1:].reshape(-1), reduction="sum")
    byte = (nll + tokens.size(0) * math.log(256)) / tokens.numel()
    return dict(loss=config.lambda_byte * byte, byte_loss=byte,
                actions=(), probabilities=(), eligible=())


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


class Metrics:
    """Accumulate byte costs per byte, native objectives per window, and gate rates per opportunity."""

    def __init__(self, config):
        self.coarse_key = "coarse_" + getattr(config, "coarse_objective", "l1")
        self.bytes = self.windows = 0
        self.byte_nll = self.coarse = self.route = 0.0
        self.gates = []

    def add(self, result, tokens):
        self.bytes += tokens.numel()
        self.windows += tokens.size(0)
        self.byte_nll += tokens.numel() * result["byte_loss"].item()
        if result["actions"]:
            self.coarse += tokens.size(0) * result["coarse_loss"].item()
            self.route += tokens.size(0) * result["route_loss"].item()
        for i, (actions, probs, eligible) in enumerate(zip(
                result["actions"], result["probabilities"], result["eligible"], strict=True)):
            if i == len(self.gates):
                self.gates.append(dict(eligible=0, emitted=0, probability_sum=0., lengths=Counter()))
            gate = self.gates[i]
            gate["eligible"] += eligible.sum().item()
            gate["emitted"] += actions.sum().item()
            gate["probability_sum"] += (probs.detach().float() * eligible).sum().item()
            gate["lengths"].update(emitted_lengths(actions))

    def summary(self):
        byte_nll = self.byte_nll / self.bytes
        metrics = dict(byte_nll=byte_nll, byte_perplexity=math.exp(byte_nll), gates=[])
        for gate in self.gates:
            count = gate["eligible"]
            metrics["gates"].append(dict(
                eligible=count, emitted=gate["emitted"],
                emission_frequency=gate["emitted"] / count if count else None,
                emission_probability=gate["probability_sum"] / count if count else None,
                token_length_counts_bytes=dict(sorted(gate["lengths"].items())),
            ))
        if self.gates:
            metrics[self.coarse_key] = self.coarse / self.windows
            metrics["route_surrogate"] = self.route / self.windows
        return metrics


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


@torch.no_grad()
def initial_reference(config, instances, stream, starts, device):
    reference = {"starts": starts, "models": {}}
    for name, model in instances.items():
        model.eval()
        masks = []
        metrics = Metrics(config)
        for start in starts:
            tokens = windows(stream, [start], config.length, device)
            with autocast(device):
                result = score(model, tokens, config)
            metrics.add(result, tokens)
            masks.append(tuple(mask.cpu() for mask in result["actions"]))
            del result
        reference["models"][name] = {"masks": masks, "metrics": metrics.summary()}
    return reference


def randomized_routes(actions, generator):
    # A common permutation preserves nesting and the count of effective
    # boundaries at every level. The final byte cannot affect a future byte.
    order = torch.rand(actions[0][..., :-1].shape, generator=generator).argsort(-1).to(actions[0].device)
    return tuple(torch.cat((mask[..., :-1].gather(-1, order), mask[..., -1:]), -1) for mask in actions)


@torch.no_grad()
def evaluate_models(config, instances, reference, device):
    stream = open_bytes(config.data, config.eval_split)
    starts = reference["starts"]
    report = dict(split=config.eval_split, windows=len(starts), window_length=config.length,
                  bytes_scored=sum(min(config.length, len(stream) - start) for start in starts),
                  models={}, at_initialization={}, comparisons={})
    for name, model in instances.items():
        model.eval()
        torch.manual_seed(config.seed + 3)
        shuffle = torch.Generator().manual_seed(config.seed + 4)
        saved = reference["models"][name]
        report["at_initialization"][name] = saved["metrics"]
        learned = Metrics(config)
        controls = {}
        examples = []
        for i, start in enumerate(starts):
            tokens = windows(stream, [start], config.length, device)
            with autocast(device):
                result = score(model, tokens, config)
                learned.add(result, tokens)
                actions = result["actions"]
                del result
                if not actions:
                    continue
                random_masks = randomized_routes(actions, shuffle)
                modes = (
                    ("initialization_routes", tuple(m.to(device) for m in saved["masks"][i]), False),
                    ("randomized_routes", random_masks, False),
                    ("zero_coarse_prediction", actions, True),
                )
                for mode, masks, ablate in modes:
                    replay = score(model, tokens, config, actions=masks, ablate_coarse=ablate)
                    controls.setdefault(mode, Metrics(config)).add(replay, tokens)
                    del replay
                if i < 3:
                    examples.append(dict(offset=start,
                                         learned=[boundary_example(tokens, m) for m in actions],
                                         randomized=[boundary_example(tokens, m) for m in random_masks]))
        report["models"][name] = learned.summary()
        if controls:
            comparison = {mode: metrics.summary() for mode, metrics in controls.items()}
            comparison["boundary_examples"] = examples
            comparison[learned.coarse_key + "_on_initial_routes"] = {
                "at_initialization": saved["metrics"][learned.coarse_key],
                "after_training": comparison["initialization_routes"][learned.coarse_key],
            }
            report["comparisons"][name] = comparison
    return report


def train(config, out, device):
    for field in ("steps", "length", "batch_size", "eval_windows", "log_every", "head_dim", "width"):
        if getattr(config, field) < 1:
            raise ValueError(f"{field} must be positive")
    if any(len(layers) > 1 for layers in config.layers_per_scale) and config.group_size < 2:
        raise ValueError("group_size must be at least two for learned boundaries")
    if config.group_size < 1:
        raise ValueError("group_size must be positive")
    use_graph = getattr(config, "cuda_graph_backbone", False)
    if use_graph and config.residual_taps is not None:
        raise ValueError("--cuda-graph-backbone requires the standard byte backbone; --residual-taps uses a different forward pass")
    coarse_cache = getattr(config, "coarse_graph_cache", None)
    if coarse_cache is None:
        coarse_cache = 2 if use_graph else 0
    config.coarse_graph_cache = coarse_cache
    if coarse_cache < 0:
        raise ValueError("--coarse-graph-cache must be nonnegative")
    if coarse_cache and config.residual_taps is not None:
        raise ValueError("--coarse-graph-cache applies to the standard hierarchy")
    train_bytes = open_bytes(config.data, "train")
    if config.epochs is not None:
        if config.epochs < 1:
            raise ValueError("epochs must be positive")
        per_epoch = math.ceil(math.ceil(len(train_bytes) / config.length) / config.batch_size)
        config.steps = per_epoch * config.epochs
    torch.manual_seed(config.seed)
    instances = models(config, device)
    out.mkdir(parents=True, exist_ok=True)
    filenames = ("config.json", "initial_routes.pt", "heldout.pt", "weights.pt", "training.jsonl", "evaluation.json")
    if any((out / name).exists() for name in filenames):
        raise FileExistsError(f"run artifacts already exist in {out}")
    with (out / "config.json").open("x") as file:
        json.dump(vars(config), file, indent=2)
        file.write("\n")
    opts = {name: torch.optim.AdamW(model.parameters(), lr=config.lr) for name, model in instances.items()}
    heldout = open_bytes(config.data, config.eval_split)
    starts = (list(range(0, len(heldout), config.length)) if config.full_validation else
              offsets(heldout, config.length, config.eval_windows, np.random.default_rng(config.seed + 1)))
    reference = initial_reference(config, instances, heldout, starts, device)
    torch.save(reference, out / "heldout.pt")
    rng = np.random.default_rng(config.seed)
    torch.manual_seed(config.seed + 2)
    graphs = {}
    batch_shape = (config.batch_size, config.length)
    for name, model in instances.items():
        model.train()
        graphs[name] = {}
        if use_graph:
            graphs[name]["byte_backbone"] = capture_byte_backbone(model, config.batch_size, config.length, device)
        if coarse_cache and len(model.scales) > 1:
            graphs[name]["coarse_backbone"] = CoarseBackboneGraphs(model, max_shapes=coarse_cache)
    with (out / "training.jsonl").open("w") as log:
        for step, batch in enumerate(training_batches(config, train_bytes, rng), 1):
            lr = cosine_lr(step, config.steps, config.lr) if config.cosine else config.lr
            for opt in opts.values():
                opt.zero_grad(set_to_none=True)
                for group in opt.param_groups:
                    group["lr"] = lr
            # The short final corpus window participates in the same update.
            by_length = {}
            for start in batch:
                by_length.setdefault(min(config.length, len(train_bytes) - start), []).append(start)
            logging = step == 1 or step == config.steps or step % config.log_every == 0
            metrics = {name: Metrics(config) for name in instances} if logging else {}
            for length, starts in by_length.items():
                tokens = windows(train_bytes, starts, length, device)
                for name, model in instances.items():
                    with autocast(device):
                        kwargs = graphs[name] if tokens.shape == batch_shape else {}
                        result = score(model, tokens, config, **kwargs)
                    (result["loss"] * (len(starts) / len(batch))).backward()
                    if logging:
                        metrics[name].add(result, tokens)
                    del result
            for opt in opts.values():
                opt.step()
            if logging:
                row = json.dumps(dict(step=step, lr=lr, models={n: m.summary() for n, m in metrics.items()}),
                                 allow_nan=False)
                print(row, flush=True)
                log.write(row + "\n")
                log.flush()
            if config.epochs and step % per_epoch == 0 and step < config.steps:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.type == "cuda" else []):
                    report = evaluate_models(config, instances, reference, device)
                save_json(out / f"evaluation-epoch-{step // per_epoch}.json", report)
                for model in instances.values():
                    model.train()
    for runtime in graphs.values():
        if "coarse_backbone" in runtime:
            runtime["coarse_backbone"].clear()
    torch.save({n: m.state_dict() for n, m in instances.items()}, out / "weights.pt")
    return evaluate_models(config, instances, reference, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="train requested scale layouts on matched WikiText windows")
    evaluation = commands.add_parser("evaluate", help="evaluate saved weights and replay validation routes")
    for command in (training, evaluation):
        command.add_argument("--output", required=True, help="directory for weights, routes and metrics")
        command.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None, help="compile the shared byte readout and objective")
        command.add_argument("--device", default="auto", choices=["auto", "cuda"])
    training.add_argument("--cuda-graph-backbone", action=argparse.BooleanOptionalAction, default=None,
                          help="replay the training byte backbone on full-sized batches using a CUDA graph")
    training.add_argument("--coarse-graph-cache", type=int,
                          help="maximum replay shapes per coarse scale (default 2 with byte replay, 0 disables)")
    training.add_argument("--readout-pooling", choices=["concat", "channel-attention"], default="concat")
    training.add_argument("--pooling", choices=POOLING_METHODS, default="mean")
    training.add_argument("--layers-per-scale", type=int, nargs="+", action="append",
                          help="positive layer counts from bytes to coarsest scale; repeat for each model")
    training.add_argument("--residual-taps", type=int, nargs="+",
                          help="select a skip-readout experiment on a single byte-resolution model")
    training.add_argument("--width", type=int, default=64)
    training.add_argument("--head-dim", type=int, default=32)
    training.add_argument("--lambda-byte", type=float, default=1.)
    training.add_argument("--coarse-objective", choices=["l1", "cosine"], default="l1")
    training.add_argument("--lambda-coarse", type=float, default=1.)
    training.add_argument("--routing-decay", type=float, default=1.0, help="per-byte routing discount in [0, 1]")
    training.add_argument("--lambda-route", type=float, default=1.)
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
    training.add_argument("--eval-windows", type=int, default=4)
    training.add_argument("--log-every", type=int, default=10)
    training.add_argument("--lr", type=float, default=3e-4)
    training.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("the vendored Gated DeltaNet kernels require CUDA")
    out = Path(args.output)
    device = torch.device("cuda")
    if args.command == "train":
        if args.compile is None:
            args.compile = args.residual_taps is None
        if args.cuda_graph_backbone is None:
            args.cuda_graph_backbone = args.residual_taps is None
        args.layers_per_scale = args.layers_per_scale or [[3]]
        args.data = str(Path(args.data).resolve())
        report = train(args, out, device)
    else:
        config = argparse.Namespace(**json.loads((out / "config.json").read_text()))
        if args.compile is not None:
            config.compile = args.compile
        instances = models(config, device)
        weights = torch.load(out / "weights.pt", map_location=device, weights_only=True)
        for name, model in instances.items():
            model.load_state_dict(weights[name])
        reference = torch.load(out / "heldout.pt", map_location="cpu", weights_only=True)
        report = evaluate_models(config, instances, reference, device)
    save_json(out / "evaluation.json", report)
    print(json.dumps({name: metrics["byte_perplexity"] for name, metrics in report["models"].items()}))


if __name__ == "__main__":
    main()
