"""Train and compare byte predictors on matched corpus windows."""
from contextlib import ExitStack
import json
import time
import math
from pathlib import Path

import numpy as np
import torch

from model.runtime.execution import TrainingExecution
from cuda_runtime.memory_metrics import allocator_usage
from experiments.tools.microbatch import backward_microbatch


from experiments.data import open_bytes, offsets, windows, book_windows, training_windows, training_batches
from experiments.tools.optimizer import make_training_optimizer, optimizer_step, set_learning_rate, learning_rate_metrics
from experiments.tools.model_factory import models
from experiments.tools.metrics import Metrics
from experiments.tools.evaluation import initial_reference, evaluate_models
from experiments.tools.scoring import autocast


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
    from experiments.tools.config import normalize_config
    config = normalize_config(config)
    with ExitStack() as resources:
        return _train(config, out, device, resources)


def _train(config, out, device, resources):
    minimum_lr = config.min_lr
    execution_batch = config.microbatch_size or config.batch_size
    full_step_replay = config.cuda_graph_train_step
    train_bytes = open_bytes(config.data, "train")
    drop_book_tails = config.drop_book_tails
    train_lengths, excluded_nul = training_windows(config, train_bytes)
    if config.epochs is not None:
        window_count = len(train_lengths) if train_lengths is not None else math.ceil(len(train_bytes) / config.length)
        per_epoch = (window_count // config.batch_size if drop_book_tails else
                     math.ceil(window_count / config.batch_size))
        if per_epoch == 0:
            raise ValueError("no complete training batch available")
        config.steps = per_epoch * config.epochs
    schedule_steps = config.cosine_schedule_steps or config.steps
    if schedule_steps < config.steps:
        raise ValueError("cosine schedule steps must cover the requested training steps")
    torch.manual_seed(config.seed)
    instances = models(config, device)
    cpu_threads = config.cpu_threads
    if cpu_threads is not None:
        torch.set_num_threads(cpu_threads)
    out.mkdir(parents=True, exist_ok=True)
    filenames = ("config.json", "initial_routes.pt", "heldout.pt", "weights.pt", "training.jsonl", "evaluation.json")
    if any((out / name).exists() for name in filenames):
        raise FileExistsError(f"run artifacts already exist in {out}")
    from experiments.tools.provenance import write_runtime_identity
    runtime_record = write_runtime_identity(out)
    (out / 'training_filter.json').write_text(json.dumps(dict(
        rule='exclude all-NUL tiled training windows only', excluded_starts=excluded_nul,
        excluded_windows=len(excluded_nul)))+'\n')
    from copy import copy
    from experiments.tools.replay_costs import ensure_replay_costs
    execution_configs = {}
    for (name, model), layers in zip(instances.items(), config.layers_per_scale):
        setup = copy(config)
        setup.layers_per_scale = [layers]
        setup.replay_costs = ensure_replay_costs(model, setup)
        execution_configs[name] = setup
    if len(execution_configs) == 1:
        config.replay_costs = next(iter(execution_configs.values())).replay_costs
    save_json(out / 'replay-cost-artifacts.json',
              {name: setup.replay_costs for name, setup in execution_configs.items()})
    with (out / "config.json").open("x") as file:
        json.dump(vars(config), file, indent=2)
        file.write("\n")
    opts = {name: make_training_optimizer(model, config) for name, model in instances.items()}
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
    executions = {}
    for name, model in instances.items():
        model.train()
        executions[name] = TrainingExecution(model, opts[name], execution_configs[name])
        runtime_cleanup.callback(executions[name].close)
    train_starts = list(train_lengths) if train_lengths is not None else None
    loader = None
    if config.pinned_input:
        from experiments.tools.input_pipeline import PinnedWindowLoader
        loader = resources.enter_context(PinnedWindowLoader(train_bytes, config.batch_size, config.length, device))
    tail_steps = config.loss_tail_steps
    tail_sums = {n: torch.zeros((), device=device, dtype=torch.float64) for n in instances} if tail_steps else {}
    tail_counts = {n: 0 for n in instances}
    from experiments.tools.training_telemetry import TrainingTelemetry, compact_replay_stats, buffered_telemetry
    book_boundaries=(np.load(Path(config.data)/'train_offsets.npy').tolist() if config.within_book else [])
    telemetry={n:TrainingTelemetry(out/'ceiling_events.jsonl',model_name=n,book_offsets=book_boundaries,levels=len(m.gates))
               for n,m in instances.items() if getattr(m,'gates',())}
    for n,tracker in telemetry.items():instances[n].training_observer=tracker
    from cuda_runtime.utilization import NvmlSampler, window_average
    gpu_sampler=None;gpu_utilization_error=None
    if device.type=='cuda':
        try:
            gpu_sampler=NvmlSampler(uuid=torch.cuda.get_device_properties(device).uuid,interval=1.)
            resources.callback(gpu_sampler.close)
            gpu_sampler.start()
        except Exception as error:
            gpu_utilization_error=repr(error)
            if gpu_sampler is not None:gpu_sampler.close()
            gpu_sampler=None
    previous_log_step=0;previous_log_elapsed=0.
    training_started = time.perf_counter()
    with (out / "training.jsonl").open("w") as log, buffered_telemetry(telemetry):
        for step, batch in enumerate(training_batches(config, train_bytes, rng, train_starts), 1):
            lr = cosine_lr(step, schedule_steps, config.lr, minimum_lr) if config.cosine else config.lr
            for name, opt in opts.items():
                if executions[name].static_step is None:
                    opt.zero_grad(set_to_none=True)
                set_learning_rate(opt, lr)
            # The short final corpus window participates in the same update.
            by_length = {}
            for row, start in enumerate(batch):
                length = train_lengths[start] if train_lengths is not None else min(config.length, len(train_bytes) - start)
                by_length.setdefault(length, []).append((row, start))
            details_every = config.log_details_every
            details = bool(details_every and step % details_every == 0)
            logging = step == 1 or step == config.steps or step % config.log_every == 0 or details
            metrics = {name: Metrics(config, details=details) for name in instances} if logging else {}
            processed = {name: 0 for name in instances}
            for length, rows in by_length.items():
                starts = [start for _, start in rows]
                tokens = loader.load(starts, length) if loader is not None else windows(train_bytes, starts, length, device)
                for name, model in instances.items():
                    for offset in range(0, len(tokens), execution_batch):
                        part = tokens[offset:offset + execution_batch]
                        if name in telemetry:
                            source_starts=starts[offset:offset+len(part)]
                            telemetry[name].begin(step,[dict(batch_row=rows[offset+j][0],source_byte_offset=int(start)) for j,start in enumerate(source_starts)])
                        with autocast(device):
                            result = executions[name](part)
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
                    optimizer_step(instances[name], opt, config.max_grad_norm)
            for execution in executions.values():
                execution.finish_step()
            if step == 1 or step % config.checkpoint_every == 0 or step == config.steps:
                save_weights(out, instances)
                print(f"Saved weights.pt at step {step}", flush=True)
            retain_every = config.retain_checkpoint_every
            if step in config.retain_checkpoint_steps or (retain_every and step % retain_every == 0):
                save_weights(out, instances, f"weights-step-{step}.pt")
                print(f"Retained weights-step-{step}.pt", flush=True)
            if logging:
                report = dict(step=step, elapsed_seconds=time.perf_counter() - training_started, **learning_rate_metrics(config, lr),
                              models={n: m.summary() for n, m in metrics.items()},
                              replay={n: execution.stats() for n, execution in executions.items() if execution.backbone is not None})
                if not config.detailed_replay_logging:
                    report['replay']={n:compact_replay_stats(v) for n,v in report['replay'].items()}
                elapsed=report['elapsed_seconds']
                report['mean_step_wall_ms']=1000*(elapsed-previous_log_elapsed)/(step-previous_log_step)
                report['gpu_utilization']=window_average(gpu_sampler.samples,
                    training_started+previous_log_elapsed,training_started+elapsed) if gpu_sampler else None
                report['vram']=allocator_usage(device)
                report['gpu_utilization_error']=gpu_utilization_error or (gpu_sampler.error if gpu_sampler else None)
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
    training_ended=time.perf_counter()
    if gpu_sampler is not None:gpu_sampler.close()
    for tracker in telemetry.values():tracker.flush()
    save_json(out/'training-summary.json',dict(steps=config.steps,elapsed_seconds=training_ended-training_started,
              gpu_utilization=window_average(gpu_sampler.samples,training_started,training_ended) if gpu_sampler else None,
              gpu_utilization_error=gpu_utilization_error or (gpu_sampler.error if gpu_sampler else None),
              vram=allocator_usage(device),
              runtime=runtime_record,
              ceiling={n:t.summary() for n,t in telemetry.items()},
              replay={n:compact_replay_stats(execution.stats()) for n,execution in executions.items() if execution.backbone is not None}))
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
