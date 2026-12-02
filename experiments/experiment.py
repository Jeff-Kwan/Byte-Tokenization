"""Train and compare byte predictors on matched corpus windows."""
import argparse
from collections import Counter
from contextlib import nullcontext
import json
import time
import math
from pathlib import Path

import numpy as np
import torch

from experiments.backbone_graph import AttentionBackboneGraphs
from experiments.microbatch import backward_microbatch
from model.attention_hierarchy import AttentionHierarchy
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
    return torch.from_numpy(batch).to(device=device).long()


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


def filter_all_nul_windows(stream, lengths):
    """Exclude only windows entirely equal to byte0; never rewrite source bytes."""
    kept = {}; excluded = []
    for start, length in lengths.items():
        if np.any(stream[start:start + length]): kept[start] = length
        else: excluded.append(start)
    return kept, excluded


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


def cosine_lr(step, steps, peak, minimum=0.):
    progress = (step - 1) / max(steps - 1, 1)
    return minimum + (peak - minimum) * (1 + math.cos(math.pi * progress)) / 2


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


def _gate_output_decay(groups, model, weight_decay):
    """Split only scalar gate readout weights, preserving their LR group."""
    if weight_decay is None:
        return groups
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("gate output weight decay must be finite and nonnegative")
    weights = set()
    for gate in getattr(model, "gates", ()):
        output = gate[-1] if isinstance(gate, torch.nn.Sequential) else gate
        if not isinstance(output, torch.nn.Linear) or output.out_features != 1:
            raise ValueError("gate output decay requires a scalar linear readout")
        weights.add(id(output.weight))
    result = []
    for group in groups:
        special = [p for p in group["params"] if id(p) in weights]
        ordinary = [p for p in group["params"] if id(p) not in weights]
        if ordinary:
            result.append(dict(group, params=ordinary))
        if special:
            result.append(dict(group, params=special, weight_decay=weight_decay))
    return result


def _exclude_bias_norm_decay(groups, model):
    """Split decay within each LR group by module role, not tensor rank."""
    norm_types = (torch.nn.LayerNorm, torch.nn.RMSNorm, torch.nn.GroupNorm,
                  torch.nn.modules.batchnorm._NormBase,
                  torch.nn.modules.instancenorm._InstanceNorm)
    exempt = set()
    for module in model.modules():
        for name, parameter in module.named_parameters(recurse=False):
            if name == "bias" or isinstance(module, norm_types):
                exempt.add(id(parameter))
    result = []
    for group in groups:
        for no_decay in (False, True):
            parameters = [p for p in group['params'] if (id(p) in exempt) == no_decay]
            if parameters:
                result.append(dict(group, params=parameters, **({'weight_decay': 0.} if no_decay else {})))
    return result


def _optimizer_groups(groups, model, gate_output_weight_decay):
    return _exclude_bias_norm_decay(_gate_output_decay(groups, model, gate_output_weight_decay), model)


def make_optimizer(model, lr, gate_lr_multiplier=DEFAULT_GATE_LR_MULTIPLIER,
                   tokenizer_lr_multiplier=None, gate_output_weight_decay=None, weight_decay=.01,
                   fused=None, capturable=False):
    """Separate emission-gate weights, or the whole tokenizer group, from the rest."""
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight decay must be finite and nonnegative")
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
        groups = [dict(params=rest, lr=lr, lr_multiplier=1.),
                  dict(params=tokenizer, lr=lr * tokenizer_lr_multiplier, lr_multiplier=tokenizer_lr_multiplier)]
        return torch.optim.AdamW(_optimizer_groups(groups, model, gate_output_weight_decay), lr=lr, weight_decay=weight_decay, fused=fused, capturable=capturable)
    gate_ids = {id(p) for gate in getattr(model, "gates", ()) for p in gate.parameters()}
    gate, rest = [], []
    for parameter in model.parameters():
        (gate if id(parameter) in gate_ids else rest).append(parameter)
    groups = [dict(params=rest, lr=lr, lr_multiplier=1.)]
    if gate:
        groups.append(dict(params=gate, lr=lr * gate_lr_multiplier, lr_multiplier=gate_lr_multiplier))
    return torch.optim.AdamW(_optimizer_groups(groups, model, gate_output_weight_decay), lr=lr, weight_decay=weight_decay, fused=fused, capturable=capturable)


def optimizer_step(model, optimizer, max_grad_norm=None):
    """Clip the accumulated global model gradient before AdamW updates."""
    norm = None
    if max_grad_norm is not None:
        if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
            raise ValueError("max gradient norm must be finite and positive")
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    return norm


def set_learning_rate(optimizer, lr):
    for group in optimizer.param_groups:
        value = lr * group["lr_multiplier"]
        if isinstance(group["lr"], torch.Tensor):
            group["lr"].fill_(value)
        else:
            group["lr"] = value


def learning_rate_metrics(config, lr):
    tokenizer = getattr(config, "tokenizer_lr_multiplier", None)
    rates = dict(lr=lr, gate_lr=lr * (tokenizer if tokenizer is not None else config.gate_lr_multiplier))
    if tokenizer is not None:
        rates["tokenizer_lr"] = lr * tokenizer
    return rates


def autocast(device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def models(config, device):
    if torch.device(device).type == 'cuda':
        from execution.backend_lifetime import install_backend_lifetime_guards
        install_backend_lifetime_guards()
    models_by_name = {}
    compile_objective = getattr(config, "compile", False)
    if getattr(config, "architecture", "attention") != "attention":
        raise ValueError("only the attention architecture is active; GDN, conv and hybrid models are archived under archive/")
    if getattr(config, "residual_taps", None) is not None or getattr(config, "lambda_coarse", 0):
        raise ValueError("retired readout and coarse-forecast options are archived; only the attention hierarchy is active")
    for layers in config.layers_per_scale:
        if not layers or min(layers) < 1:
            raise ValueError("each scale must have positive depth")
        if len(layers) > 3:
            raise ValueError("the attention hierarchy supports one, two or three scales")
        layer_widths = getattr(config, "layer_widths", None)
        coarse_width = getattr(config, "coarse_width", None)
        scale_widths=getattr(config,'scale_widths',None)
        if scale_widths is not None:
            if coarse_width is not None or len(scale_widths)!=len(layers) or scale_widths[0]!=config.width or len(layers)<2:
                raise ValueError('scale-widths must match hierarchy scales and start at width; cannot combine with coarse-width')
            if len(layers)==2:coarse_width=scale_widths[1]

        if coarse_width is not None and (len(layers) != 2 or layer_widths):
            raise ValueError("--coarse-width requires a two-scale hierarchy")
        name = "-".join(map(str, layers))
        if layer_widths:
            if tuple(layers) != (len(layer_widths),):
                raise ValueError("--layer-widths requires a matching single baseline depth")
            name += "-widths-" + "-".join(map(str, layer_widths))
        if coarse_width is not None:
            name += f"-widths-{config.width}-{coarse_width}"
        elif scale_widths is not None:
            name += '-widths-'+'-'.join(map(str,scale_widths))
        if name in models_by_name:
            raise ValueError(f"duplicate model specification {name}")
        if config.width % config.head_dim:
            raise ValueError("head dimension must divide width")
        from model.multiscale_attention import MultiscaleAttentionHierarchy
        constructor = MultiscaleAttentionHierarchy if len(layers) == 3 else AttentionHierarchy
        if layer_widths:
            from functools import partial
            from model.variable_width_attention import VariableWidthAttentionBaseline
            constructor = partial(VariableWidthAttentionBaseline, widths=layer_widths)
        extra={}
        if getattr(config,'layer_mixers',None):
            if not layer_widths:raise ValueError('layer-mixers requires a variable-width baseline')
            extra['layer_mixers']=config.layer_mixers
        if len(layers)==3:
            extra=dict(scale_widths=scale_widths,post_depths=getattr(config,'post_scale_layers',None) or (1,1))
            if coarse_width is not None:raise ValueError('three scales use scale-widths, not coarse-width')
        elif getattr(config,'post_scale_layers',None):raise ValueError('post-scale-layers requires three scales')
        model = constructor(
            layers, dim=config.width, heads=config.width // config.head_dim,
            window=getattr(config, "attention_window", 128), mlp_ratio=getattr(config, "mlp_ratio", 4),
            lambda_byte=config.lambda_byte, lambda_route=config.lambda_route,
            rl_objective=getattr(config, "rl_objective", "reinforce"),
            gate_policy_link=getattr(config, "gate_policy_link", "sigmoid"),
            policy_temperature=getattr(config, "policy_temperature", 1.),
            value_loss=getattr(config, "value_loss", "mse"),
            route_flip_probability=getattr(config, "route_flip_probability", None),
            value_exclude_reference=getattr(config, "value_exclude_reference", False),
            route_exclude_reference=getattr(config, "route_exclude_reference", False),
            deterministic_ntp_route=getattr(config, "deterministic_ntp_route", False),
            value_huber_delta=getattr(config, "value_huber_delta", 1.),
            lambda_count_advantage=getattr(config, "lambda_count_advantage", 0.),
            lambda_emit=getattr(config, "lambda_emit", 0.),
            lambda_emit_levels=getattr(config, "lambda_emit_levels", None),
            emission_ceiling=getattr(config, "emission_ceiling", None),
            emit_penalty_power=getattr(config, "emit_penalty_power", 1),
            lambda_gate_confidence=getattr(config, "lambda_gate_confidence", 0.),
            gate_confidence_bound=getattr(config, "gate_confidence_bound", 4.),
            token_count_penalty=getattr(config, "token_count_penalty", False),
            init_emit_prob=getattr(config, "init_emit_prob", 0.2),
            emission_gate=getattr(config, "emission_gate", "linear"),
            gate_weight_limit=getattr(config, "gate_weight_limit", 4.),
            coarse_dim=coarse_width,
            pooling_factory=POOLING_METHODS[getattr(config, "pooling", "mean")],
            routing_decay=getattr(config, "routing_decay", 1.0),
            count_modulated_advantage=getattr(config, "count_modulated_advantage", False),
            count_horizon_prior=getattr(config, "count_horizon_prior", False),
            count_standardized_advantage=getattr(config, "count_standardized_advantage", False),
            efficiency_temperature=getattr(config, "efficiency_temperature", 8.),
            efficiency_normalization=getattr(config, "efficiency_normalization", "mean"),
            scale_integration=(getattr(config, "scale_integration", None) or
                               ("concat" if coarse_width is not None and coarse_width != config.width else "film")),
            post_depth=getattr(config, "post_fine_layers", 0),**extra).to(device)
        stage_mixers=getattr(config,'stage_mixers',None)
        if stage_mixers is not None:
            if getattr(config,'coarse_mixer','swa')!='swa':raise ValueError('choose stage-mixers or coarse-mixer, not both')
            from model.global_attention import configure_coarse_mixers
            configure_coarse_mixers(model,stage_mixers)
        elif getattr(config,'coarse_mixer','swa')=='global-rope':
            from model.global_attention import use_coarse_rope
            use_coarse_rope(model)
        if getattr(config, "scale_integration", None) in ("film", "co-modulation", "slot-flex") and getattr(model, "merge", None) is not None:
            model.merge.use_compile = bool(getattr(config, "compile", False))
            if hasattr(model,'middle_merge'):model.middle_merge.use_compile=bool(getattr(config,'compile',False))
        if getattr(config,"group_size",2) == 1 and config.lambda_route == 0:
            for gate in model.gates:gate.requires_grad_(False)
        if hasattr(model,'middle_post'):model.coarse_bucket_size=getattr(config,'coarse_bucket_size',1024)
        model.deduplicate_routes = getattr(config, "deduplicate_routes", False)
        model.single_route_ntp = getattr(config, "single_route_ntp", False)
        model.optimize_routes = getattr(config, "optimize_routes", False)
        if getattr(config, "deterministic_ntp_route", False):
            if not model.single_route_ntp or not model.route_exclude_reference or len(model.gates)!=1:
                raise ValueError("deterministic NTP requires single-route NTP, reference exclusion, one gate")
            model.gates[0].reset_parameters()
            with torch.no_grad():
                probability = config.init_emit_prob
                model.gates[0].bias.fill_(math.log(probability / (1 - probability)))
        if getattr(config, "fused_regions", True):
            from model.fused_regions import enable_fused_regions
            enable_fused_regions(model)
        if compile_objective:
            model.compile_byte_objective()
        models_by_name[name] = model
    return models_by_name


def score(model, tokens, config, **kwargs):
    if not getattr(model, "training", True):
        kwargs.setdefault("threshold", None if getattr(config, "stochastic_evaluation", False) else 0.5)
    return model(tokens, config.group_size, **kwargs)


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


def emitted_length_histogram(actions):
    """Device histogram of completed intervals, including duplicate routes."""
    length = actions.size(-1)
    positions = torch.arange(1, length + 1, device=actions.device)
    ends = torch.where(actions, positions, 0).cummax(-1).values
    previous = torch.nn.functional.pad(ends[..., :-1], (1, 0))
    lengths = positions - previous
    histogram = torch.zeros(length + 1, dtype=torch.int64, device=actions.device)
    histogram.scatter_add_(0, lengths.flatten(), actions.to(torch.int64).flatten())
    return histogram


class Metrics:
    """Accumulate detached device summaries, then transfer one packed report.

    Training callers disable details unless a histogram was requested. Evaluation
    keeps full diagnostics by default. Sparse training logs describe logged
    batches, not averages of unlogged steps.
    """

    def __init__(self, config, *, details=True):
        self.coarse_key = "coarse_" + getattr(config, "coarse_objective", "l1")
        if getattr(config, "architecture", "gdn") in ("conv", "hybrid", "attention"):
            self.coarse_key = None
        self.details = details
        self.bytes = self.windows = 0
        self.has_ntp = False
        self.prediction_bytes = 0
        self.ceiling_rejected = 0
        self._values = None
        self._histograms = []
        self._gate_count = None

    @torch.no_grad()
    def add(self, result, tokens):
        self.bytes += tokens.numel()
        self.windows += tokens.size(0)
        self.has_ntp |= "ntp_loss" in result
        active = result.get('prediction_active')
        accepted = result.get('prediction_windows', tokens.size(0) if active is None else None)
        if accepted is None: raise ValueError('ceiling result lacks host prediction-window count')
        self.prediction_bytes += accepted * tokens.size(1)
        self.ceiling_rejected += tokens.size(0) - accepted
        device = result["byte_loss"].device
        def scalar(value):
            return (value.detach().double() if isinstance(value, torch.Tensor) else
                    torch.full((), value, device=device, dtype=torch.float64))
        values = [scalar(result["byte_loss"]) * tokens.numel(),
                  scalar(result["coarse_loss"]) * tokens.size(0) if self.coarse_key and result["actions"] else scalar(0.),
                  scalar(result["route_loss"]) * tokens.size(0) if result["actions"] else scalar(0.),
                  scalar(result.get("ntp_loss", 0.)) * tokens.numel(),
                  scalar(result.get("unique_routes", 0))]
        count = len(result["actions"])
        if self._gate_count is None:
            self._gate_count = count
        if count != self._gate_count:
            raise ValueError("gate count changed within a metrics accumulator")
        for i, (actions, probs, eligible) in enumerate(zip(
                result["actions"], result["probabilities"], result["eligible"], strict=True)):
            values.extend([eligible.sum().double(), actions.sum().double(),
                           (probs.detach().float() * eligible).sum().double()])
            if self.details:
                histogram = emitted_length_histogram(actions)
                if i == len(self._histograms):
                    self._histograms.append(histogram)
                else:
                    previous = self._histograms[i]
                    width = max(previous.numel(), histogram.numel())
                    self._histograms[i] = (torch.nn.functional.pad(previous, (0, width - previous.numel())) +
                                           torch.nn.functional.pad(histogram, (0, width - histogram.numel())))
        packed = torch.stack(values)
        self._values = packed if self._values is None else self._values + packed

    def summary(self):
        if self._values is None:
            raise ValueError("cannot summarize empty metrics")
        # Histograms join the same transfer; only small count arrays reach Python.
        packed = torch.cat([self._values, *(h.double() for h in self._histograms)])
        values = packed.cpu().tolist()
        byte_nll = values[0] / self.prediction_bytes if self.prediction_bytes else None
        metrics = dict(byte_nll=byte_nll, byte_perplexity=math.exp(byte_nll) if byte_nll is not None else None, gates=[], ceiling_rejected_windows=self.ceiling_rejected, prediction_bytes=self.prediction_bytes)
        cursor = self._values.numel()
        for i in range(self._gate_count):
            eligible, emitted, probability = values[5+3*i:8+3*i]
            gate = dict(eligible=int(eligible), emitted=int(emitted),
                        emission_frequency=emitted / eligible if eligible else None,
                        emission_probability=probability / eligible if eligible else None)
            if self.details:
                size = self._histograms[i].numel()
                gate["token_length_counts_bytes"] = {length:int(count) for length, count in
                                                     enumerate(values[cursor:cursor+size]) if count}
                cursor += size
            metrics["gates"].append(gate)
        if values[4]:
            metrics["executed_routes_per_window"] = values[4] / self.windows
        if self.has_ntp:
            metrics["ntp_nll"] = values[3] / self.prediction_bytes if self.prediction_bytes else None
        if self._gate_count:
            if self.coarse_key:
                metrics[self.coarse_key] = values[1] / self.windows
            metrics["route_surrogate"] = values[2] / self.windows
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
    report = dict(emission_policy="stochastic" if getattr(config, "stochastic_evaluation", False) else "threshold-0.5",
                  split=config.eval_split, windows=len(starts), window_length=config.length,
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
                if not diagnostics or not actions:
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


def save_weights(out, instances, filename="weights.pt"):
    # Publish only a complete snapshot; a concurrent evaluator sees either version.
    pending = out / "weights.pending.pt"
    try:
        torch.save({name: model.state_dict() for name, model in instances.items()}, pending)
        pending.replace(out / filename)
    finally:
        pending.unlink(missing_ok=True)


def initialize_tokenizer(instances, checkpoint):
    """Warm-start only the first tokenizer stage; retain fresh downstream weights."""
    import hashlib
    path=Path(checkpoint)
    source=torch.load(path,map_location='cpu',weights_only=True)
    prefixes=('embedding.','stages.0.','gates.0.','pooling.0.','pool_norms.0.')
    loaded={}
    for name,model in instances.items():
        if name not in source:raise ValueError(f'initializer lacks model {name}')
        state=model.state_dict()
        keys=[key for key in state if key.startswith(prefixes)]
        for key in keys:
            if key not in source[name] or source[name][key].shape!=state[key].shape:
                raise ValueError(f'incompatible tokenizer initializer: {name}/{key}')
            state[key]=source[name][key]
        model.load_state_dict(state,strict=True)
        loaded[name]=keys
    return dict(checkpoint=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),loaded=loaded)


def train(config, out, device):
    minimum_lr = getattr(config, "min_lr", 0.)
    if not math.isfinite(minimum_lr) or not 0 <= minimum_lr <= config.lr:
        raise ValueError("min LR must be finite and between zero and peak LR")
    max_grad_norm = getattr(config, "max_grad_norm", None)
    if max_grad_norm is not None and (not math.isfinite(max_grad_norm) or max_grad_norm <= 0):
        raise ValueError("max gradient norm must be finite and positive")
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
    if any(len(layers) > 1 for layers in config.layers_per_scale) and config.group_size < 2 and config.lambda_route != 0:
        raise ValueError("group_size must be at least two for learned boundaries")
    if getattr(config, "log_details_every", 0) < 0:
        raise ValueError("log details interval must be nonnegative")
    if config.group_size < 1:
        raise ValueError("group_size must be positive")
    microbatch_size = getattr(config, "microbatch_size", None)
    if microbatch_size is not None and not 1 <= microbatch_size <= config.batch_size:
        raise ValueError("microbatch size must be between 1 and batch size")
    execution_batch = microbatch_size or config.batch_size
    full_step_replay = getattr(config, "cuda_graph_train_step", False)
    if full_step_replay and (microbatch_size is not None or max_grad_norm is not None or not getattr(config, "drop_book_tails", False)
                             or not getattr(config, "compile_whole_baseline", False)
                             or any(len(layers) != 1 for layers in config.layers_per_scale)):
        raise ValueError("complete-step replay requires a whole-compiled baseline, full training windows/batches, and no microbatching or clipping")
    use_graph = getattr(config, "cuda_graph_backbone", False)
    coarse_cache = getattr(config, "coarse_graph_cache", None)
    if coarse_cache is None:
        coarse_cache = 2 if use_graph else 0
    config.coarse_graph_cache = coarse_cache
    forward_replay = getattr(config, "cuda_graph_forward", False)
    selected_replay = getattr(config, "cuda_graph_selected", False)
    if forward_replay:
        raise ValueError('--cuda-graph-forward is retired; use whole-baseline compilation and complete-step replay')
    if use_graph and not selected_replay:
        raise ValueError('stage-only replay is retired; use --cuda-graph-selected with single-route NTP, or static whole-baseline replay')
    if selected_replay and not (use_graph and getattr(config, "single_route_ntp", False)
                                and getattr(config, "optimize_routes", False)
                                and any(len(layers) > 1 for layers in config.layers_per_scale)):
        raise ValueError("--cuda-graph-selected requires hierarchy single-route NTP, optimized routes and backbone replay")
    if coarse_cache < 0:
        raise ValueError("--coarse-graph-cache must be nonnegative")
    if any(n < 1 for n in getattr(config, "retain_checkpoint_steps", [])):
        raise ValueError("retained checkpoint steps must be positive")
    if getattr(config, "retain_checkpoint_every", None) is not None and config.retain_checkpoint_every < 1:
        raise ValueError("retained checkpoint interval must be positive")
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
    excluded_nul = []
    if train_lengths is not None and getattr(config, 'filter_all_nul_windows', True):
        train_lengths, excluded_nul = filter_all_nul_windows(train_bytes, train_lengths)
    if config.epochs is not None:
        if config.epochs < 1:
            raise ValueError("epochs must be positive")
        window_count = len(train_lengths) if train_lengths is not None else math.ceil(len(train_bytes) / config.length)
        per_epoch = (window_count // config.batch_size if drop_book_tails else
                     math.ceil(window_count / config.batch_size))
        if per_epoch == 0:
            raise ValueError("no complete training batch available")
        config.steps = per_epoch * config.epochs
    schedule_steps = getattr(config, "cosine_schedule_steps", None) or config.steps
    if schedule_steps < config.steps:
        raise ValueError("cosine schedule steps must cover the requested training steps")
    torch.manual_seed(config.seed)
    instances = models(config, device)
    initialization = (initialize_tokenizer(instances, config.init_tokenizer_from)
                      if getattr(config, 'init_tokenizer_from', None) else None)
    cpu_threads = getattr(config, "cpu_threads", None)
    if cpu_threads is not None:
        if cpu_threads < 1:
            raise ValueError("CPU thread count must be positive")
        torch.set_num_threads(cpu_threads)
    if microbatch_size and any(getattr(model, "lambda_emit", 0.) and len(getattr(model, "gates", ())) > 1
                               and getattr(model, "emit_penalty_power", 1) == 1
                               for model in instances.values()):
        raise ValueError("microbatching the linear mean-probability penalty currently requires a single gate")
    out.mkdir(parents=True, exist_ok=True)
    filenames = ("config.json", "initial_routes.pt", "heldout.pt", "weights.pt", "training.jsonl", "evaluation.json")
    if any((out / name).exists() for name in filenames):
        raise FileExistsError(f"run artifacts already exist in {out}")
    (out / 'training_filter.json').write_text(json.dumps(dict(
        rule='exclude all-NUL tiled training windows only', excluded_starts=excluded_nul,
        excluded_windows=len(excluded_nul)))+'\n')
    with (out / "config.json").open("x") as file:
        json.dump(vars(config), file, indent=2)
        file.write("\n")
    if initialization is not None:
        (out/'initialization.json').write_text(json.dumps(initialization,indent=2)+'\n')
    opts = {name: make_optimizer(model, config.lr, config.gate_lr_multiplier, config.tokenizer_lr_multiplier,
                                 getattr(config, "gate_output_weight_decay", None),
                                 weight_decay=getattr(config, "weight_decay", .01),
                                 fused=True if full_step_replay else None, capturable=full_step_replay)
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
    execution_kwargs = {}
    batch_shape = (execution_batch, config.length)
    for name, model in instances.items():
        model.train()
        graphs[name] = {}
        if getattr(config, "compile_whole_baseline", False):
            if model.gates or forward_replay or use_graph:
                raise ValueError("whole baseline compile requires a baseline and no manual replay")
            from experiments.compiled_baseline import compile_baseline
            execution_models[name] = compile_baseline(model, config.length)
        elif use_graph:
            graphs[name]["stage_backbone"] = AttentionBackboneGraphs(model, coarse_cache, reward_replay=getattr(config, "cuda_graph_reward", False), routing_replay=getattr(config, "cuda_graph_routing", False),
                coarse_bucket_size=getattr(config, "coarse_bucket_size", 128),
                reward_cache=getattr(config, "reward_graph_cache", None),
                reward_cache_policy=getattr(config, "reward_cache_policy", "bucket"),
                bucket_reward_rows=getattr(config, "bucket_reward_rows", False),
                reward_cache_gib=getattr(config, "reward_graph_cache_gib", None),
                reward_admission_hits=getattr(config, "reward_graph_admission_hits", None),
                selected_replay=selected_replay and bool(model.gates))
        execution_kwargs[name] = ({"stage_backbone": graphs[name]["stage_backbone"]}
                                  if "stage_backbone" in graphs[name] else {})
    train_starts = list(train_lengths) if train_lengths is not None else None
    loader = None
    if getattr(config, "pinned_input", False):
        from experiments.input_pipeline import PinnedWindowLoader
        loader = PinnedWindowLoader(train_bytes, config.batch_size, config.length, device)
    step_engines = {}
    tail_steps = getattr(config, "loss_tail_steps", 0)
    if tail_steps < 0:raise ValueError("loss-tail-steps must be nonnegative")
    tail_sums = {n: torch.zeros((), device=device, dtype=torch.float64) for n in instances} if tail_steps else {}
    tail_counts = {n: 0 for n in instances}
    from experiments.training_telemetry import TrainingTelemetry, compact_replay_stats, buffered_telemetry
    book_boundaries=(np.load(Path(config.data)/'train_offsets.npy').tolist() if getattr(config,'within_book',False) else [])
    telemetry={n:TrainingTelemetry(out/'ceiling_events.jsonl',model_name=n,book_offsets=book_boundaries,levels=len(m.gates))
               for n,m in instances.items() if getattr(m,'gates',())}
    for n,tracker in telemetry.items():instances[n].training_observer=tracker
    previous_log_step=0;previous_log_elapsed=0.
    training_started = time.perf_counter()
    with (out / "training.jsonl").open("w") as log, buffered_telemetry(telemetry):
        for step, batch in enumerate(training_batches(config, train_bytes, rng, train_starts), 1):
            lr = cosine_lr(step, schedule_steps, config.lr, minimum_lr) if config.cosine else config.lr
            for name, opt in opts.items():
                if name not in step_engines:
                    opt.zero_grad(set_to_none=True)
                set_learning_rate(opt, lr)
            # The short final corpus window participates in the same update.
            by_length = {}
            for start in batch:
                length = train_lengths[start] if train_lengths is not None else min(config.length, len(train_bytes) - start)
                by_length.setdefault(length, []).append(start)
            details_every = getattr(config, "log_details_every", 0)
            details = bool(details_every and step % details_every == 0)
            logging = step == 1 or step == config.steps or step % config.log_every == 0 or details
            metrics = {name: Metrics(config, details=details) for name in instances} if logging else {}
            processed = {name: 0 for name in instances}
            for length, starts in by_length.items():
                tokens = loader.load(starts, length) if loader is not None else windows(train_bytes, starts, length, device)
                for name, model in instances.items():
                    for offset in range(0, len(tokens), execution_batch):
                        part = tokens[offset:offset + execution_batch]
                        if name in telemetry:
                            source_starts=starts[offset:offset+len(part)]
                            # Batch identity survives length grouping and microbatching.
                            locations=[i for i,start in enumerate(batch) if (train_lengths[start] if train_lengths is not None else min(config.length,len(train_bytes)-start)) == length]
                            telemetry[name].begin(step,[dict(batch_row=locations[offset+j],source_byte_offset=int(start)) for j,start in enumerate(source_starts)])
                        with autocast(device):
                            if full_step_replay:
                                if part.shape != batch_shape:
                                    raise ValueError("complete-step replay received an unexpected batch shape")
                                if name not in step_engines:
                                    from experiments.static_baseline_step import StaticBaselineStep
                                    step_engines[name] = StaticBaselineStep(model, execution_models[name], opts[name], part)
                                result = step_engines[name](part)
                            elif part.shape == batch_shape:
                                result = score(execution_models[name], part, config, **execution_kwargs[name])
                            else:
                                result = score(model, part, config, **execution_kwargs[name])
                        processed[name] += len(part)
                        if not full_step_replay:
                            backward_microbatch(result["loss"], model, weight=len(part) / len(batch),
                                                more_microbatches=processed[name] < len(batch))
                        if tail_steps and step > config.steps - tail_steps:
                            tail_sums[name].add_(result.get("ntp_loss", result["byte_loss"]).detach().double() * len(part))
                            tail_counts[name] += len(part)
                        if logging:
                            metrics[name].add(result, part)
                        del result
                if loader is not None:
                    loader.mark_consumed()
            for name, opt in opts.items():
                if not full_step_replay:
                    optimizer_step(instances[name], opt, getattr(config, "max_grad_norm", None))
            for runtime in graphs.values():
                backbone=runtime.get("stage_backbone")
                if backbone is not None:backbone.step_boundary()
            if step == 1 or step % config.checkpoint_every == 0 or step == config.steps:
                save_weights(out, instances)
                print(f"Saved weights.pt at step {step}", flush=True)
            retain_every = getattr(config, "retain_checkpoint_every", None)
            if step in getattr(config, "retain_checkpoint_steps", []) or (retain_every and step % retain_every == 0):
                save_weights(out, instances, f"weights-step-{step}.pt")
                print(f"Retained weights-step-{step}.pt", flush=True)
            if logging:
                report = dict(step=step, elapsed_seconds=time.perf_counter() - training_started, **learning_rate_metrics(config, lr),
                              models={n: m.summary() for n, m in metrics.items()},
                              replay={n: runtime["stage_backbone"].stats()
                                      for n, runtime in graphs.items() if runtime})
                if not getattr(config,'detailed_replay_logging',False):
                    report['replay']={n:compact_replay_stats(v) for n,v in report['replay'].items()}
                elapsed=report['elapsed_seconds']
                report['mean_step_wall_ms']=1000*(elapsed-previous_log_elapsed)/(step-previous_log_step)
                report['ceiling']={n:t.summary() for n,t in telemetry.items()}
                previous_log_step,previous_log_elapsed=step,elapsed
                for tracker in telemetry.values():tracker.flush()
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
    for tracker in telemetry.values():tracker.flush()
    save_json(out/'training-summary.json',dict(steps=config.steps,elapsed_seconds=time.perf_counter()-training_started,
              ceiling={n:t.summary() for n,t in telemetry.items()},
              replay={n:compact_replay_stats(v['stage_backbone'].stats()) for n,v in graphs.items() if v}))
    for model in instances.values():
        if hasattr(model,'training_observer'):del model.training_observer
    if loader is not None:
        loader.close()
    for runtime in graphs.values():
        if "stage_backbone" in runtime:
            runtime["stage_backbone"].clear()
    if tail_steps:
        save_json(out / "training-tail.json", dict(steps=min(tail_steps, config.steps), models={n: float(tail_sums[n] / tail_counts[n]) for n in instances}))
    return evaluate_models(config, instances, reference, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="train requested scale layouts on matched WikiText windows")
    evaluation = commands.add_parser("evaluate", help="evaluate saved weights and replay validation routes")
    for command in (training, evaluation):
        command.add_argument("--output", required=True, help="directory for weights, routes and metrics")
        command.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None, help="compile the byte readout and loss")
        command.add_argument("--stochastic-evaluation", action="store_true",
                             help="sample validation emissions instead of default deterministic p>=0.5")
        command.add_argument("--device", default="auto", choices=["auto", "cuda"])
    training.add_argument("--cuda-graph-train-step", action="store_true", help="capture complete static baseline forward/backward/fused-AdamW step; requires whole-baseline compile and full batches")
    training.add_argument("--compile-whole-baseline", action="store_true", help="compile the complete fixed-shape baseline and byte CE; validation uses the native model")
    training.add_argument("--cuda-graph-backbone", action=argparse.BooleanOptionalAction, default=None,
                          help="enable hierarchy encoder/gate and decoder region replay")
    training.add_argument("--cuda-graph-selected", action="store_true",
                          help="replay encoder, policy preparation, selected predictor and joint loss; requires --single-route-ntp --optimize-routes")
    training.add_argument("--cpu-threads", type=int, help="CPU workers after seeded model initialization")
    training.add_argument("--coarse-bucket-size", type=int, default=128)
    training.add_argument("--reward-graph-cache-gib", type=float)
    training.add_argument("--reward-cache-policy", choices=["bucket"], default="bucket", help="Adaptive bucket scheduling for reward, selected and backbone caches")
    training.add_argument("--reward-graph-cache", type=int)
    training.add_argument("--reward-graph-admission-hits", type=int,
                          help="recent occurrences before reward capture; omitted preserves existing admission policy")
    training.add_argument("--bucket-reward-rows", action="store_true")
    training.add_argument("--cuda-graph-routing", action="store_true",
                          help="replay the original training policy objective and gate backward")
    training.add_argument("--cuda-graph-reward", action="store_true",
                          help="forward-only replay of packed no-grad rewards for single-route NTP")
    training.add_argument("--coarse-graph-cache", type=int,
                          help="maximum cached coarse-stage shapes (default 2 with replay; 0 disables coarse replay)")
    training.add_argument("--deduplicate-routes", action="store_true",
                          help="execute each unique sampled boundary mask once per window")
    training.add_argument("--pinned-input", action="store_true",
                          help="stage byte windows through two reusable pinned host/device buffers")
    training.add_argument("--fused-regions", action=argparse.BooleanOptionalAction, default=True, help="locally torch.compile native RMSNorm and residual MLP arithmetic")
    training.add_argument("--optimize-routes", action="store_true",
                          help="use consolidated exact route metadata for single-route NTP")
    training.add_argument("--single-route-ntp", action="store_true",
                          help="differentiate byte NTP through slot zero; score all routes for RL")
    training.add_argument("--retain-checkpoint-steps", type=int, nargs="*", default=[],
                          help="retain diagnostic weight snapshots at these steps")
    training.add_argument("--retain-checkpoint-every", type=int,
                          help="retain diagnostic weight snapshots every N steps (default disabled)")
    training.add_argument("--architecture", choices=["attention"], default="attention",
                          help="only the SWA attention hierarchy is active; GDN, conv and hybrid models are archived")
    training.add_argument("--scale-integration", choices=["concat", "film", "co-modulation", "slot-flex", "slot-direct"], default=None,
                          help="coarse-to-fine integration (default film)")
    training.add_argument("--init-tokenizer-from", help="initialize embedding, first fine stage, gate and pooling from checkpoint; downstream stays random")
    training.add_argument('--scale-widths',type=int,nargs='+',help='channel widths from fine to coarsest')
    training.add_argument('--post-scale-layers',type=int,nargs=2,help='three-scale decoder depths: middle then byte')
    training.add_argument('--stage-mixers',nargs='+',choices=['swa','global-rope'],help='independent middle/coarsest encoder mixers; middle decoder follows middle choice')
    training.add_argument("--coarse-mixer", choices=["swa", "global-rope"], default="swa",
                          help="coarse-stage mixer: existing SWA or global Flash SDPA with coarse-index RoPE")
    training.add_argument("--coarse-width", type=int, help="coarse channel width for a two-scale hierarchy; fine/post width follows --width")
    training.add_argument("--layer-mixers", nargs="+", choices=["swa","global-rope"], help="per-block mixers for a variable-width baseline")
    training.add_argument("--layer-widths", type=int, nargs="+", help="per-block widths for a single-scale baseline; normalized linear projections at width changes")
    training.add_argument("--attention-window", type=int, default=128)
    training.add_argument("--post-fine-layers", type=int, default=0,
                          help="byte-resolution blocks applied after coarse-to-fine fusion (default 0)")
    training.add_argument("--mlp-ratio", type=int, default=4)
    training.add_argument("--max-grad-norm", type=float, default=None,
                          help="clip global model gradient L2 norm before each optimizer step (default disabled)")
    training.add_argument("--gate-output-weight-decay", type=float, default=None,
                          help="override AdamW decay for each gate's final projection weight only (default 0.01)")
    training.add_argument("--gate-lr-multiplier", type=float, default=DEFAULT_GATE_LR_MULTIPLIER,
                          help="emission-gate learning rate relative to the model (default 0.1), including cosine decay")
    training.add_argument("--tokenizer-lr-multiplier", type=float,
                          help="learning rate for the whole fine tokenizer (embedding, fine stage, gate, pooling, fusion) "
                               "relative to the coarse stage and readout; requires --gate-lr-multiplier 1")
    training.add_argument("--count-standardized-advantage", action="store_true",
                          help="modulate reward advantages by efficiency Z scores using the selected normalization; replaces token penalties")
    training.add_argument("--efficiency-normalization", choices=["mean", "mass", "sign-mass"], default="mean",
                          help="mean: positive mean-one; mass: positive mass; sign-mass: preserve positive and negative masses separately")
    training.add_argument("--efficiency-temperature", type=float, default=8.,
                          help="temperature for standardized efficiency modulation (default 8)")
    training.add_argument("--count-horizon-prior", action="store_true",
                          help="add init emission probability times discounted horizon to the count pseudocount")
    training.add_argument("--count-modulated-advantage", action="store_true",
                          help="scale positive reward advantages by LOO/own discounted emission counts; replaces token penalties")
    training.add_argument("--lambda-count-advantage", type=float, help="undiscounted token-count advantage weight (default 0.01, or 0 when another emission penalty is selected)")
    training.add_argument("--lambda-gate-confidence", type=float, default=0., help="weight of mean squared policy-logit excess above the bound")
    training.add_argument("--gate-confidence-bound", type=float, default=4., help="absolute policy-logit bound for confidence penalty")
    training.add_argument("--emit-penalty-power", type=int, choices=[1, 2], default=1, help="power of the eligible-position mean emission probability")
    training.add_argument("--lambda-emit", type=float, default=0., help="direct loss weight on mean emission probability")
    training.add_argument("--detailed-replay-logging", action="store_true", help="opt-in full residency/scheduling diagnostics in training logs")
    training.add_argument("--emission-ceiling", type=lambda x: None if x.lower() == 'none' else float(x), default=.5,
                          help="training per-window sampled emission ceiling; 'none' disables")
    training.add_argument("--filter-all-nul-windows", action=argparse.BooleanOptionalAction, default=True,
                          help="exclude all-NUL tiled within-book training windows")
    training.add_argument("--lambda-emit-levels", type=float, nargs="+", default=None,
                          help="per-emission-scale weights, fine to coarse; overrides --lambda-emit")
    training.add_argument("--token-count-penalty", action="store_true", help="add each route's normalized emitted count to every byte routing cost")
    training.add_argument("--init-emit-prob", type=float)
    training.add_argument("--emission-gate", choices=["linear", "mlp", "mlp-softnorm", "mlp-centered-softnorm", "mlp-centered"])
    training.add_argument("--gate-weight-limit", type=float, default=4.,
                          help="soft output-weight norm bound for mlp-softnorm (default 4)")
    training.add_argument("--pooling", choices=POOLING_METHODS)
    training.add_argument("--layers-per-scale", type=int, nargs="+", action="append",
                          help="positive layer counts from bytes to coarsest scale; repeat for each model")
    training.add_argument("--width", type=int, default=64)
    training.add_argument("--head-dim", type=int, default=32)
    training.add_argument("--lambda-byte", type=float, default=1.)
    training.add_argument("--routing-decay", type=float, help="per-byte routing discount in [0, 1]")
    training.add_argument("--gate-policy-link", choices=["sigmoid", "sinh-sigmoid", "asinh-sigmoid"], default="sigmoid")
    training.add_argument("--rl-objective", choices=["reinforce", "action-value"], default="reinforce")
    training.add_argument("--policy-temperature", type=float, default=1.,
                          help="Boltzmann beta for action-value sampling: sigmoid(utility / beta)")
    training.add_argument("--deterministic-ntp-route", action="store_true", help="threshold NTP route, independent stochastic RL routes, standard linear gate initialization")
    training.add_argument("--route-exclude-reference", action="store_true",
                          help="exclude byte-NTP reference from correlated REINFORCE; group-size includes reference")
    training.add_argument("--value-exclude-reference", action="store_true",
                          help="exclude byte-NTP route zero from correlated value comparisons; group-size includes reference")
    training.add_argument("--route-flip-probability", type=float, default=None,
                          help="training routes 1..G-1 flip on-policy route zero with this per-bit probability")
    training.add_argument("--value-loss", choices=["mse", "huber"], default="mse")
    training.add_argument("--value-huber-delta", type=float, default=1.)
    training.add_argument("--lambda-route", "--lambda-value", dest="lambda_route", type=float, default=1.,
                          help="routing loss weight (lambda_v for action-value)")
    training.add_argument("--data", default=str(ROOT / "data/wikitext-103/bytes"))
    training.add_argument("--eval-split", choices=["validation", "test"], default="validation")
    training.add_argument("--length", type=int, default=8192)
    training.add_argument("--microbatch-size", type=int,
                          help="windows per forward/backward (default full batch); all trajectories stay together, one optimizer update per batch")
    training.add_argument("--group-size", type=int, default=8)
    duration = training.add_mutually_exclusive_group()
    duration.add_argument("--steps", type=int, default=1000)
    duration.add_argument("--epochs", type=int, help="shuffle nonoverlapping windows once per epoch")
    training.add_argument("--cosine-schedule-steps", type=int,
                          help="optional cosine horizon for a truncated diagnostic run (default training steps)")
    training.add_argument("--cosine", action="store_true", help="decay LR from --lr to --min-lr over the full run")
    training.add_argument("--within-book", action="store_true", help="tile each book independently using split offsets")
    training.add_argument("--drop-book-tails", action="store_true",
                          help="train on full within-book windows and full batches; keep all validation bytes")
    training.add_argument("--full-validation", action="store_true", help="score every held-out byte once")
    training.add_argument("--routing-diagnostics", action="store_true",
                          help="evaluate initialization and three routing controls on the held-out split")
    training.add_argument("--batch-size", type=int, default=1, help="independent byte windows per step")
    training.add_argument("--eval-windows", type=int, default=4)
    training.add_argument("--loss-tail-steps", type=int, default=0, help="opt-in mean byte NTP over the final N updates")
    training.add_argument("--checkpoint-every", type=int, default=1000, help="replace weights.pt every N completed optimizer steps")
    training.add_argument("--log-every", type=int, default=200)
    training.add_argument("--log-details-every", type=int, default=0,
                          help="training token-length histogram interval; 0 disables training histograms")
    training.add_argument("--min-lr", type=float, default=0., help="cosine decay endpoint (default zero)")
    training.add_argument("--weight-decay", type=float, default=.01, help="AdamW decay for all parameters (default 0.01)")
    training.add_argument("--lr", type=float, default=3e-4)
    training.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    out = Path(args.output)
    device = torch.device("cuda")
    if args.command == "train":
        if (args.rl_objective == "action-value" or args.count_modulated_advantage or args.count_standardized_advantage) and args.lambda_count_advantage is None:
            args.lambda_count_advantage = 0.
        args.lambda_count_advantage = count_advantage_weight(
            args.lambda_count_advantage, (max(args.lambda_emit_levels) if args.lambda_emit_levels else args.lambda_emit), args.token_count_penalty)
        args.scale_integration = args.scale_integration or ("concat" if args.coarse_width is not None else "film")
        args.pooling = args.pooling or "projected-residual-attention"
        args.emission_gate = args.emission_gate or "mlp"
        args.layers_per_scale = args.layers_per_scale or [[2], [1, 1]]
        if args.init_emit_prob is None:
            args.init_emit_prob = .2
        if args.routing_decay is None:
            args.routing_decay = 1.
        if args.compile is None:
            args.compile = True
        if args.cuda_graph_backbone is None:
            args.cuda_graph_backbone = True
        args.data = str(Path(args.data).resolve())
        report = train(args, out, device)
    else:
        config = argparse.Namespace(**json.loads((out / "config.json").read_text()))
        config.stochastic_evaluation = args.stochastic_evaluation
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
