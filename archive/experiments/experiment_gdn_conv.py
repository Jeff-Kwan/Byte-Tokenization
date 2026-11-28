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

from experiments.backbone_graph import AttentionBackboneGraphs, CoarseBackboneGraphs, HybridBackboneGraphs, capture_byte_backbone
from experiments.microbatch import backward_microbatch
from model.conv_unet import ConvUNet
from model.attention_hierarchy import AttentionHierarchy
from model.hybrid import HybridModel
from model.gdn import make_tap_model
from model.hierarchy import HierarchicalModel
from model.pooling import POOLING_METHODS
from model.routed import count_advantage_weight


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GATE_LR_MULTIPLIER = 0.1


def open_bytes(data, split):
    return np.memmap(Path(data) / f"{split}.bin", dtype=np.uint8, mode="r")


def offsets(stream, length, count, rng):
    if len(stream) < length:
        raise ValueError(f"requested {length} bytes from a {len(stream)}-byte split")
    return rng.integers(0, len(stream) - length + 1, size=count).tolist()


def windows(stream, starts, length, device):
    batch = np.stack([stream[start:start + length] for start in starts])
    return torch.from_numpy(batch).to(device=device, dtype=torch.long)


def book_windows(data, split, stream_size, length, *, drop_tails=False):
    boundaries = np.load(Path(data) / f"{split}_offsets.npy", allow_pickle=False)
    if (boundaries.ndim != 1 or boundaries.dtype.kind not in "iu" or len(boundaries) < 2
            or boundaries[0] != 0 or boundaries[-1] != stream_size
            or np.any(boundaries[1:] < boundaries[:-1])):
        raise ValueError(f"invalid book offsets for {split}")
    return {start: min(length, int(end) - start)
            for begin, end in zip(boundaries[:-1], boundaries[1:])
            for start in range(int(begin), int(end), length)
            if not drop_tails or start + length <= end}


def training_batches(config, stream, rng, starts=None):
    if config.epochs is None and starts is None:
        for _ in range(config.steps):
            yield offsets(stream, config.length, config.batch_size, rng)
        return
    if starts is None:
        starts = np.arange(0, len(stream), config.length)
    batches_per_pass = (len(starts) // config.batch_size if getattr(config, "drop_book_tails", False)
                        else math.ceil(len(starts) / config.batch_size))
    if not batches_per_pass:
        raise ValueError("no complete training batch available")
    passes = config.epochs or math.ceil(config.steps / batches_per_pass)
    emitted = 0
    for _ in range(passes):
        order = rng.permutation(starts)
        stop = len(order)
        if getattr(config, "drop_book_tails", False):
            stop -= stop % config.batch_size
        for i in range(0, stop, config.batch_size):
            yield order[i:i + config.batch_size].tolist()
            emitted += 1
            if config.epochs is None and emitted == config.steps:
                return


def cosine_lr(step, steps, peak):
    progress = (step - 1) / max(steps - 1, 1)
    return peak * (1 + math.cos(math.pi * progress)) / 2


def tokenizer_parameters(model):
    """Fine-stage encoder through token fusion.

    Covers the fine embedding, the first (fine) stage, the emission gate, the
    interval pooling with its normalization, and the scale-fusion module, but
    not the coarse stage or the readout.
    """
    stages = getattr(model, "stages", None)
    if stages is None or len(stages) == 0:
        raise ValueError("tokenizer LR multiplier requires a model with fine stages")
    modules = [getattr(model, "embedding", None), stages[0]]
    modules.extend(getattr(model, "gates", ()) or ())
    modules.extend(getattr(model, "pooling", ()) or ())
    modules.extend(getattr(model, "pool_norms", ()) or ())
    modules.append(getattr(model, "merge", None))
    return [p for module in modules if module is not None for p in module.parameters()]


def make_optimizer(model, lr, gate_lr_multiplier=DEFAULT_GATE_LR_MULTIPLIER,
                   tokenizer_lr_multiplier=None):
    """Separate emission-gate weights, or the whole tokenizer group, from the rest."""
    if not math.isfinite(gate_lr_multiplier) or gate_lr_multiplier < 0:
        raise ValueError("gate LR multiplier must be finite and nonnegative")
    if tokenizer_lr_multiplier is not None:
        if (not math.isfinite(tokenizer_lr_multiplier) or tokenizer_lr_multiplier <= 0):
            raise ValueError("tokenizer LR multiplier must be finite and positive")
        if gate_lr_multiplier != 1:
            raise ValueError("a tokenizer LR multiplier covers the gate; set the gate multiplier to 1")
        tokenizer_ids = {id(p) for p in tokenizer_parameters(model)}
        tokenizer, rest = [], []
        for parameter in model.parameters():
            (tokenizer if id(parameter) in tokenizer_ids else rest).append(parameter)
        if not tokenizer:
            raise ValueError("tokenizer LR multiplier found no tokenizer parameters")
        return torch.optim.AdamW([
            dict(params=rest, lr=lr, lr_multiplier=1.),
            dict(params=tokenizer, lr=lr * tokenizer_lr_multiplier, lr_multiplier=tokenizer_lr_multiplier),
        ], lr=lr)
    gate_ids = {id(p) for gate in getattr(model, "gates", ()) for p in gate.parameters()}
    gate, rest = [], []
    for parameter in model.parameters():
        (gate if id(parameter) in gate_ids else rest).append(parameter)
    groups = [dict(params=rest, lr=lr, lr_multiplier=1.)]
    if gate:
        groups.append(dict(params=gate, lr=lr * gate_lr_multiplier, lr_multiplier=gate_lr_multiplier))
    return torch.optim.AdamW(groups, lr=lr)


def set_learning_rate(optimizer, lr):
    for group in optimizer.param_groups:
        group["lr"] = lr * group["lr_multiplier"]


def autocast(device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def models(config, device):
    models_by_name = {}
    compile_objective = getattr(config, "compile", False)
    convolutional = getattr(config, "architecture", "gdn") == "conv"
    hybrid = getattr(config, "architecture", "gdn") == "hybrid"
    attention = getattr(config, "architecture", "gdn") == "attention"
    if (getattr(config, "count_modulated_advantage", False) or
            getattr(config, "count_horizon_prior", False) or
            getattr(config, "count_standardized_advantage", False)) and not (convolutional or hybrid or attention):
        raise ValueError("count modulation is supported for convolutional, hybrid and attention models")
    if getattr(config, "scale_integration", "concat") != "concat" and not (convolutional or attention):
        raise ValueError("FiLM scale integration applies to convolutional U-Nets and attention hierarchies")
    if getattr(config, "fixed_emit_stride", None) is not None and not convolutional:
        raise ValueError("fixed emission is supported for convolutional hierarchies")
    if (convolutional or hybrid or attention) and (config.residual_taps is not None or config.lambda_coarse or
                          getattr(config, "readout_pooling", "concat") != "concat"):
        raise ValueError("conv uses decoder skips and byte/routing losses")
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
        if not layers or (not hybrid and min(layers) < 1):
            raise ValueError("each scale must have positive depth")
        name = "-".join(map(str, layers))
        if name in models_by_name:
            raise ValueError(f"duplicate model specification {name}")
        common = dict(
            dim=config.width, lambda_byte=config.lambda_byte, lambda_route=config.lambda_route,
            lambda_count_advantage=getattr(config, "lambda_count_advantage", 0.),
            lambda_emit=getattr(config, "lambda_emit", 0.),
            token_count_penalty=getattr(config, "token_count_penalty", False),
            init_emit_prob=getattr(config, "init_emit_prob", 0.2),
            emission_gate=getattr(config, "emission_gate", "linear"),
            pooling_factory=POOLING_METHODS[getattr(config, "pooling", "mean")],
            routing_decay=getattr(config, "routing_decay", 1.0))
        if convolutional or hybrid or attention:
            common.update(count_modulated_advantage=getattr(config, "count_modulated_advantage", False),
                          count_horizon_prior=getattr(config, "count_horizon_prior", False),
                          count_standardized_advantage=getattr(config, "count_standardized_advantage", False),
                          efficiency_temperature=getattr(config, "efficiency_temperature", 8.),
                          efficiency_normalization=getattr(config, "efficiency_normalization", "mean"))
        if hybrid:
            pack_coarse = getattr(config, "pack_coarse", None)
            if pack_coarse is None:
                pack_coarse = not bool(getattr(config, "coarse_graph_cache", 0))
            if pack_coarse and getattr(config, "coarse_graph_cache", 0):
                raise ValueError("packed coarse stages use eager kernels; select --no-pack-coarse for coarse replay")
            model = HybridModel(layers, head_dim=config.head_dim, kernel_size=config.kernel_size,
                                pack_coarse=pack_coarse, **common).to(device)
        elif attention:
            if config.width % config.head_dim:
                raise ValueError("head dimension must divide width")
            model = AttentionHierarchy(layers, heads=config.width // config.head_dim,
                                       window=getattr(config, "attention_window", 128),
                                       mlp_ratio=getattr(config, "mlp_ratio", 4),
                                       scale_integration=getattr(config, "scale_integration", "film"), **common).to(device)
        elif convolutional:
            model = ConvUNet(layers, kernel_size=config.kernel_size,
                            fixed_emit_stride=getattr(config, "fixed_emit_stride", None),
                            scale_integration=getattr(config, "scale_integration", "concat"), **common).to(device)
        else:
            model = HierarchicalModel(layers, head_dim=config.head_dim, lambda_coarse=config.lambda_coarse,
                                      coarse_objective=getattr(config, "coarse_objective", "l1"),
                                      readout_pooling=getattr(config, "readout_pooling", "concat"), **common).to(device)
        if compile_objective and not (convolutional and len(layers) == 1):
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
        if getattr(config, "architecture", "gdn") in ("conv", "hybrid", "attention"):
            self.coarse_key = None
        self.bytes = self.windows = 0
        self.byte_nll = self.coarse = self.route = 0.0
        self.gates = []

    def add(self, result, tokens):
        self.bytes += tokens.numel()
        self.windows += tokens.size(0)
        self.byte_nll += tokens.numel() * result["byte_loss"].item()
        if result["actions"]:
            if self.coarse_key:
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
            if self.coarse_key:
                metrics[self.coarse_key] = self.coarse / self.windows
            metrics["route_surrogate"] = self.route / self.windows
        return metrics


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


@torch.no_grad()
def initial_reference(config, instances, stream, starts, device, lengths=None):
    reference = {"starts": starts, "models": {name: {} for name in instances}}
    if lengths is not None:
        reference["lengths"] = lengths
    if not getattr(config, "routing_diagnostics", True):
        return reference
    for name, model in instances.items():
        model.eval()
        masks = []
        metrics = Metrics(config)
        for i, start in enumerate(starts):
            tokens = windows(stream, [start], lengths[i] if lengths is not None else config.length, device)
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
    diagnostics = getattr(config, "routing_diagnostics", True)
    starts = reference["starts"]
    lengths = reference.get("lengths", [min(config.length, len(stream) - start) for start in starts])
    report = dict(split=config.eval_split, windows=len(starts), window_length=config.length,
                  bytes_scored=sum(lengths),
                  models={}, at_initialization={}, comparisons={})
    for name, model in instances.items():
        model.eval()
        torch.manual_seed(config.seed + 3)
        shuffle = torch.Generator().manual_seed(config.seed + 4)
        saved = reference["models"][name]
        if diagnostics:
            report["at_initialization"][name] = saved["metrics"]
        learned = Metrics(config)
        controls = {}
        examples = []
        for i, start in enumerate(starts):
            tokens = windows(stream, [start], lengths[i], device)
            with autocast(device):
                result = score(model, tokens, config)
                learned.add(result, tokens)
                actions = result["actions"]
                del result
                if not diagnostics or not actions or getattr(model, "fixed_emit_stride", None) is not None:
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
            if learned.coarse_key:
                comparison[learned.coarse_key + "_on_initial_routes"] = {
                    "at_initialization": saved["metrics"][learned.coarse_key],
                    "after_training": comparison["initialization_routes"][learned.coarse_key],
                }
            report["comparisons"][name] = comparison
    return report


def save_weights(out, instances):
    # Publish only a complete snapshot; a concurrent evaluator sees either version.
    pending = out / "weights.pending.pt"
    try:
        torch.save({name: model.state_dict() for name, model in instances.items()}, pending)
        pending.replace(out / "weights.pt")
    finally:
        pending.unlink(missing_ok=True)


def train(config, out, device):
    config.gate_lr_multiplier = getattr(config, "gate_lr_multiplier", DEFAULT_GATE_LR_MULTIPLIER)
    config.tokenizer_lr_multiplier = getattr(config, "tokenizer_lr_multiplier", None)
    if config.tokenizer_lr_multiplier is not None:
        if (not math.isfinite(config.tokenizer_lr_multiplier) or config.tokenizer_lr_multiplier <= 0):
            raise ValueError("tokenizer LR multiplier must be finite and positive")
        if config.gate_lr_multiplier != 1:
            raise ValueError("a tokenizer LR multiplier covers the gate; set --gate-lr-multiplier 1")
    for field in ("steps", "length", "batch_size", "eval_windows", "log_every", "head_dim", "width", "checkpoint_every"):
        if getattr(config, field) < 1:
            raise ValueError(f"{field} must be positive")
    if any(len(layers) > 1 for layers in config.layers_per_scale) and config.group_size < 2 and not getattr(config, "fixed_emit_stride", None):
        raise ValueError("group_size must be at least two for learned boundaries")
    if config.group_size < 1:
        raise ValueError("group_size must be positive")
    microbatch_size = getattr(config, "microbatch_size", None)
    if microbatch_size is not None and not 1 <= microbatch_size <= config.batch_size:
        raise ValueError("microbatch size must be between 1 and batch size")
    execution_batch = microbatch_size or config.batch_size
    use_graph = getattr(config, "cuda_graph_backbone", False)
    if use_graph and config.residual_taps is not None:
        raise ValueError("--cuda-graph-backbone requires the standard byte backbone; --residual-taps uses a different forward pass")
    coarse_cache = getattr(config, "coarse_graph_cache", None)
    if coarse_cache is None:
        coarse_cache = 2 if use_graph and getattr(config, "architecture", "gdn") != "hybrid" else 0
    config.coarse_graph_cache = coarse_cache
    if coarse_cache < 0:
        raise ValueError("--coarse-graph-cache must be nonnegative")
    if coarse_cache and config.residual_taps is not None:
        raise ValueError("--coarse-graph-cache applies to the standard hierarchy")
    train_bytes = open_bytes(config.data, "train")
    train_lengths = None
    drop_book_tails = getattr(config, "drop_book_tails", False)
    if drop_book_tails and not getattr(config, "within_book", False):
        raise ValueError("--drop-book-tails requires --within-book")
    if getattr(config, "within_book", False):
        if not config.full_validation:
            raise ValueError("--within-book requires full validation")
        train_lengths = book_windows(config.data, "train", len(train_bytes), config.length,
                                     drop_tails=drop_book_tails)
    if config.epochs is not None:
        if config.epochs < 1:
            raise ValueError("epochs must be positive")
        window_count = len(train_lengths) if train_lengths is not None else math.ceil(len(train_bytes) / config.length)
        per_epoch = (window_count // config.batch_size if drop_book_tails else
                     math.ceil(window_count / config.batch_size))
        if per_epoch == 0:
            raise ValueError("no complete training batch available")
        config.steps = per_epoch * config.epochs
    torch.manual_seed(config.seed)
    instances = models(config, device)
    if microbatch_size and getattr(config, "lambda_emit", 0.) and any(
            len(getattr(model, "gates", ())) > 1 for model in instances.values()):
        raise ValueError("microbatching the mean-probability penalty currently requires a single gate")
    out.mkdir(parents=True, exist_ok=True)
    filenames = ("config.json", "initial_routes.pt", "heldout.pt", "weights.pt", "training.jsonl", "evaluation.json")
    if any((out / name).exists() for name in filenames):
        raise FileExistsError(f"run artifacts already exist in {out}")
    with (out / "config.json").open("x") as file:
        json.dump(vars(config), file, indent=2)
        file.write("\n")
    opts = {name: make_optimizer(model, config.lr, config.gate_lr_multiplier, config.tokenizer_lr_multiplier)
            for name, model in instances.items()}
    heldout = open_bytes(config.data, config.eval_split)
    starts = (list(range(0, len(heldout), config.length)) if config.full_validation else
              offsets(heldout, config.length, config.eval_windows, np.random.default_rng(config.seed + 1)))
    lengths = None
    if train_lengths is not None:
        heldout_lengths = book_windows(config.data, config.eval_split, len(heldout), config.length)
        starts, lengths = list(heldout_lengths), list(heldout_lengths.values())
    reference = initial_reference(config, instances, heldout, starts, device, lengths)
    torch.save(reference, out / "heldout.pt")
    rng = np.random.default_rng(config.seed)
    torch.manual_seed(config.seed + 2)
    graphs = {}
    execution_models = instances.copy()
    batch_shape = (execution_batch, config.length)
    for name, model in instances.items():
        model.train()
        graphs[name] = {}
        if isinstance(model, AttentionHierarchy):
            if use_graph:
                graphs[name]["stage_backbone"] = AttentionBackboneGraphs(model, coarse_cache)
            continue
        if isinstance(model, HybridModel):
            if use_graph:
                graphs[name]["hybrid_backbone"] = HybridBackboneGraphs(model, coarse_cache)
            continue
        if isinstance(model, ConvUNet):
            if not model.gates and getattr(config, "compile", False):
                execution_models[name] = torch.compile(model, fullgraph=True)
            elif model.gates and coarse_cache:
                graphs[name]["stage_backbone"] = CoarseBackboneGraphs(model, coarse_cache, convolutional=True)
            continue
        if use_graph:
            graphs[name]["byte_backbone"] = capture_byte_backbone(model, execution_batch, config.length, device)
        if coarse_cache and len(model.scales) > 1:
            graphs[name]["coarse_backbone"] = CoarseBackboneGraphs(model, max_shapes=coarse_cache)
    train_starts = list(train_lengths) if train_lengths is not None else None
    with (out / "training.jsonl").open("w") as log:
        for step, batch in enumerate(training_batches(config, train_bytes, rng, train_starts), 1):
            lr = cosine_lr(step, config.steps, config.lr) if config.cosine else config.lr
            for opt in opts.values():
                opt.zero_grad(set_to_none=True)
                set_learning_rate(opt, lr)
            # The short final corpus window participates in the same update.
            by_length = {}
            for start in batch:
                length = train_lengths[start] if train_lengths is not None else min(config.length, len(train_bytes) - start)
                by_length.setdefault(length, []).append(start)
            logging = step == 1 or step == config.steps or step % config.log_every == 0
            metrics = {name: Metrics(config) for name in instances} if logging else {}
            processed = {name: 0 for name in instances}
            for length, starts in by_length.items():
                tokens = windows(train_bytes, starts, length, device)
                for name, model in instances.items():
                    for offset in range(0, len(tokens), execution_batch):
                        part = tokens[offset:offset + execution_batch]
                        with autocast(device):
                            if part.shape == batch_shape:
                                result = score(execution_models[name], part, config, **graphs[name])
                            else:
                                result = score(model, part, config)
                        processed[name] += len(part)
                        backward_microbatch(result["loss"], model, weight=len(part) / len(batch),
                                            more_microbatches=processed[name] < len(batch))
                        if logging:
                            metrics[name].add(result, part)
                        del result
            for opt in opts.values():
                opt.step()
            if step == 1 or step % config.checkpoint_every == 0 or step == config.steps:
                save_weights(out, instances)
                print(f"Saved weights.pt at step {step}", flush=True)
            if logging:
                report = dict(step=step, lr=lr, gate_lr=lr * config.gate_lr_multiplier,
                              models={n: m.summary() for n, m in metrics.items()})
                if config.tokenizer_lr_multiplier is not None:
                    report["tokenizer_lr"] = lr * config.tokenizer_lr_multiplier
                row = json.dumps(report, allow_nan=False)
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
        for key in ("coarse_backbone", "stage_backbone", "hybrid_backbone"):
            if key in runtime:
                runtime[key].clear()
    return evaluate_models(config, instances, reference, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="train requested scale layouts on matched WikiText windows")
    evaluation = commands.add_parser("evaluate", help="evaluate saved weights and replay validation routes")
    for command in (training, evaluation):
        command.add_argument("--output", required=True, help="directory for weights, routes and metrics")
        command.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None, help="compile byte readout/loss, or the whole single-scale convolutional model for full training batches")
        command.add_argument("--device", default="auto", choices=["auto", "cuda"])
    training.add_argument("--cuda-graph-backbone", action=argparse.BooleanOptionalAction, default=None,
                          help="enable byte-stage replay or default U-Net stage replay on full training batches")
    training.add_argument("--coarse-graph-cache", type=int,
                          help="maximum cached shapes per coarse GDN scale or U-Net stage (default 0 for hybrid, otherwise 2 with replay; 0 preserves GDN/hybrid byte replay)")
    training.add_argument("--pack-coarse", action=argparse.BooleanOptionalAction, default=None,
                          help="pack hybrid coarse sequences without per-route padding (default enabled with coarse replay off)")
    training.add_argument("--architecture", choices=["gdn", "conv", "hybrid", "attention"], default="gdn")
    training.add_argument("--scale-integration", choices=["concat", "film"], default=None,
                          help="coarse-to-fine integration (attention default film; conv default concat)")
    training.add_argument("--attention-window", type=int, default=128)
    training.add_argument("--mlp-ratio", type=int, default=4)
    training.add_argument("--kernel-size", type=int, default=5)
    training.add_argument("--readout-pooling", choices=["concat", "channel-attention"], default="concat")
    training.add_argument("--gate-lr-multiplier", type=float, default=DEFAULT_GATE_LR_MULTIPLIER,
                          help="emission-gate learning rate relative to the model (default 0.1), including cosine decay")
    training.add_argument("--tokenizer-lr-multiplier", type=float,
                          help="learning rate for the whole fine tokenizer (embedding, fine stage, gate, pooling, fusion) "
                               "relative to the coarse stage and readout; requires --gate-lr-multiplier 1")
    training.add_argument("--count-standardized-advantage", action="store_true",
                          help="normalize exp(efficiency Z / temperature) over positive reward advantages; replaces token penalties (conv/hybrid)")
    training.add_argument("--efficiency-normalization", choices=["mean", "mass", "sign-mass"], default="mean",
                          help="mean: positive mean-one; mass: positive mass; sign-mass: preserve positive and negative masses separately")
    training.add_argument("--efficiency-temperature", type=float, default=8.,
                          help="temperature for standardized efficiency modulation (default 8)")
    training.add_argument("--count-horizon-prior", action="store_true",
                          help="add init emission probability times discounted horizon to the count pseudocount")
    training.add_argument("--count-modulated-advantage", action="store_true",
                          help="scale positive reward advantages by LOO/own discounted emission counts; replaces token penalties (conv/hybrid)")
    training.add_argument("--lambda-count-advantage", type=float, help="undiscounted token-count advantage weight (default 0.01, or 0 when another emission penalty is selected)")
    training.add_argument("--lambda-emit", type=float, default=0., help="direct loss weight on mean emission probability")
    training.add_argument("--token-count-penalty", action="store_true", help="add each route's normalized emitted count to every byte routing cost")
    training.add_argument("--init-emit-prob", type=float)
    training.add_argument("--fixed-emit-stride", type=int, help="emit after native positions 0, stride, 2*stride, ...")
    training.add_argument("--emission-gate", choices=["linear", "mlp"])
    training.add_argument("--pooling", choices=POOLING_METHODS)
    training.add_argument("--layers-per-scale", type=int, nargs="+", action="append",
                          help="positive layer counts from bytes to coarsest scale; repeat for each model")
    training.add_argument("--residual-taps", type=int, nargs="+",
                          help="select a skip-readout experiment on a single byte-resolution model")
    training.add_argument("--width", type=int, default=64)
    training.add_argument("--head-dim", type=int, default=32)
    training.add_argument("--lambda-byte", type=float, default=1.)
    training.add_argument("--coarse-objective", choices=["l1", "cosine"], default="l1")
    training.add_argument("--lambda-coarse", type=float, default=0.)
    training.add_argument("--routing-decay", type=float, help="per-byte routing discount in [0, 1]")
    training.add_argument("--lambda-route", type=float, default=1.)
    training.add_argument("--data", default=str(ROOT / "data/wikitext-103/bytes"))
    training.add_argument("--eval-split", choices=["validation", "test"], default="validation")
    training.add_argument("--length", type=int, default=8192)
    training.add_argument("--microbatch-size", type=int,
                          help="windows per forward/backward (default full batch); all trajectories stay together, one optimizer update per batch")
    training.add_argument("--group-size", type=int, default=8)
    duration = training.add_mutually_exclusive_group()
    duration.add_argument("--steps", type=int, default=1000)
    duration.add_argument("--epochs", type=int, help="shuffle nonoverlapping windows once per epoch")
    training.add_argument("--cosine", action="store_true", help="decay LR from --lr to zero over the full run")
    training.add_argument("--within-book", action="store_true", help="tile each book independently using split offsets")
    training.add_argument("--drop-book-tails", action="store_true",
                          help="train on full within-book windows and full batches; keep all validation bytes")
    training.add_argument("--full-validation", action="store_true", help="score every held-out byte once")
    training.add_argument("--routing-diagnostics", action="store_true",
                          help="evaluate initialization and three routing controls on the held-out split")
    training.add_argument("--batch-size", type=int, default=1, help="independent byte windows per step")
    training.add_argument("--eval-windows", type=int, default=4)
    training.add_argument("--checkpoint-every", type=int, default=250, help="replace weights.pt every N completed optimizer steps")
    training.add_argument("--log-every", type=int, default=10)
    training.add_argument("--lr", type=float, default=3e-4)
    training.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("the vendored Gated DeltaNet kernels require CUDA")
    out = Path(args.output)
    device = torch.device("cuda")
    if args.command == "train":
        if (args.count_modulated_advantage or args.count_standardized_advantage) and args.lambda_count_advantage is None:
            args.lambda_count_advantage = 0.
        args.lambda_count_advantage = count_advantage_weight(
            args.lambda_count_advantage, args.lambda_emit, args.token_count_penalty)
        conv = args.architecture == "conv"
        hybrid = args.architecture == "hybrid"
        attention = args.architecture == "attention"
        args.scale_integration = args.scale_integration or ("film" if attention else "concat")
        if attention:
            args.pooling = args.pooling or "projected-residual-attention"
            args.emission_gate = args.emission_gate or "mlp"
            args.layers_per_scale = args.layers_per_scale or [[2], [1, 1]]
        if args.init_emit_prob is None:
            args.init_emit_prob = .25 if hybrid else .2
        if args.routing_decay is None:
            args.routing_decay = .999 if hybrid else 1.
        if hybrid:
            if args.pack_coarse is None:
                args.pack_coarse = not bool(args.coarse_graph_cache)
            args.pooling = args.pooling or "projected-residual-attention"
            args.emission_gate = args.emission_gate or "mlp"
            args.layers_per_scale = args.layers_per_scale or [[4], [0, 4]]
        args.pooling = args.pooling or ("channel-attention" if conv else "mean")
        args.emission_gate = args.emission_gate or ("mlp" if conv else "linear")
        if args.compile is None:
            args.compile = args.residual_taps is None
        if args.cuda_graph_backbone is None:
            args.cuda_graph_backbone = args.residual_taps is None
        args.layers_per_scale = args.layers_per_scale or ([[6], [2, 2, 2]] if conv else [[3]])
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
