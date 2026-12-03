"""Train and compare byte predictors on matched corpus windows."""
from contextlib import ExitStack
import json
import time
import math
from pathlib import Path

import numpy as np
import torch

from model.runtime.backbone_graph import AttentionBackboneGraphs
from experiments.tools.microbatch import backward_microbatch


ROOT = Path(__file__).resolve().parents[2]
from experiments.data import open_bytes, offsets, windows, book_windows, filter_all_nul_windows, training_batches
from experiments.tools.optimizer import tokenizer_parameters, _gate_output_decay, _exclude_bias_norm_decay, _optimizer_groups, make_optimizer, optimizer_step, set_learning_rate, learning_rate_metrics
from experiments.tools.model_factory import models
from experiments.tools.metrics import emitted_lengths, boundary_example, emitted_length_histogram, Metrics
from experiments.tools.evaluation import initial_reference, randomized_routes, evaluate_models
from experiments.tools.optimizer import DEFAULT_GATE_LR_MULTIPLIER
from experiments.tools.scoring import autocast, score


def cosine_lr(step, steps, peak, minimum=0.):
    progress = (step - 1) / max(steps - 1, 1)
    return minimum + (peak - minimum) * (1 + math.cos(math.pi * progress)) / 2


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def save_weights(out, instances, filename="weights.pt"):
    # Publish only a complete snapshot; a concurrent evaluator sees either version.
    pending = out / "weights.pending.pt"
    try:
        torch.save({name: model.state_dict() for name, model in instances.items()}, pending)
        pending.replace(out / filename)
    finally:
        pending.unlink(missing_ok=True)


def train(config, out, device):
    with ExitStack() as resources:
        return _train(config, out, device, resources)


def _train(config, out, device, resources):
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
    selected_replay = getattr(config, "cuda_graph_selected", False)
    if use_graph and not selected_replay:
        raise ValueError('stage-only replay is retired; use --cuda-graph-selected with single-route NTP, or static whole-baseline replay')
    if selected_replay and not (use_graph and getattr(config, "optimize_routes", True)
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
    cpu_threads = getattr(config, "cpu_threads", None)
    if cpu_threads is not None:
        if cpu_threads < 1:
            raise ValueError("CPU thread count must be positive")
        torch.set_num_threads(cpu_threads)
    out.mkdir(parents=True, exist_ok=True)
    filenames = ("config.json", "initial_routes.pt", "heldout.pt", "weights.pt", "training.jsonl", "evaluation.json")
    if any((out / name).exists() for name in filenames):
        raise FileExistsError(f"run artifacts already exist in {out}")
    from cuda_runtime.runtime_identity import write_runtime_identity
    runtime_record = write_runtime_identity(out)
    (out / 'training_filter.json').write_text(json.dumps(dict(
        rule='exclude all-NUL tiled training windows only', excluded_starts=excluded_nul,
        excluded_windows=len(excluded_nul)))+'\n')
    with (out / "config.json").open("x") as file:
        json.dump(vars(config), file, indent=2)
        file.write("\n")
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
    runtime_cleanup = resources.enter_context(ExitStack())
    graphs = {}
    execution_models = instances.copy()
    execution_kwargs = {}
    batch_shape = (execution_batch, config.length)
    for name, model in instances.items():
        model.train()
        graphs[name] = {}
        if getattr(config, "compile_whole_baseline", False):
            if model.gates or use_graph:
                raise ValueError("whole baseline compile requires a baseline and no manual replay")
            from model.runtime.compiled_baseline import compile_baseline
            execution_models[name] = compile_baseline(model, config.length)
        elif use_graph and model.gates:
            graphs[name]["stage_backbone"] = AttentionBackboneGraphs(model, coarse_cache, reward_replay=getattr(config, "cuda_graph_reward", False),
                coarse_bucket_size=getattr(config, "coarse_bucket_size", 128),
                reward_cache=getattr(config, "reward_graph_cache", None),
                reward_cache_policy=getattr(config, "reward_cache_policy", "bucket"),
                bucket_reward_rows=getattr(config, "bucket_reward_rows", False),
                reward_cache_gib=getattr(config, "reward_graph_cache_gib", None),
                reward_admission_hits=getattr(config, "reward_graph_admission_hits", None),
                selected_replay=selected_replay and bool(model.gates))
        if "stage_backbone" in graphs[name]:
            runtime_cleanup.callback(graphs[name]["stage_backbone"].clear)
        execution_kwargs[name] = ({"stage_backbone": graphs[name]["stage_backbone"]}
                                  if "stage_backbone" in graphs[name] else {})
    train_starts = list(train_lengths) if train_lengths is not None else None
    loader = None
    if getattr(config, "pinned_input", True):
        from experiments.tools.input_pipeline import PinnedWindowLoader
        loader = resources.enter_context(PinnedWindowLoader(train_bytes, config.batch_size, config.length, device))
    step_engines = {}
    tail_steps = getattr(config, "loss_tail_steps", 0)
    if tail_steps < 0:raise ValueError("loss-tail-steps must be nonnegative")
    tail_sums = {n: torch.zeros((), device=device, dtype=torch.float64) for n in instances} if tail_steps else {}
    tail_counts = {n: 0 for n in instances}
    from experiments.tools.training_telemetry import TrainingTelemetry, compact_replay_stats, buffered_telemetry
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
                                    from model.runtime.static_baseline_step import StaticBaselineStep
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
              runtime=runtime_record,
              ceiling={n:t.summary() for n,t in telemetry.items()},
              replay={n:compact_replay_stats(v['stage_backbone'].stats()) for n,v in graphs.items() if v}))
    for model in instances.values():
        if hasattr(model,'training_observer'):del model.training_observer
    runtime_cleanup.close()
    if tail_steps:
        save_json(out / "training-tail.json", dict(steps=min(tail_steps, config.steps), models={n: float(tail_sums[n] / tail_counts[n]) for n in instances}))
    final_report = evaluate_models(config, instances, reference, device)
    if isinstance(final_report, dict):
        final_report.setdefault('runtime', runtime_record)
    return final_report


def main():
    from experiments.tools.config import build_parser, normalize_config, load_config
    parser = build_parser()
    args = normalize_config(parser.parse_args())
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    out = Path(args.output)
    device = torch.device("cuda")
    if args.command == "train":
        report = train(args, out, device)
    else:
        config = load_config(out / "config.json")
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
