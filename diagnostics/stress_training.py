"""Standalone load test: python -m diagnostics.stress_training --output runs/load-test.

Never invoked by training or profiling. Runs the exact configured batch/group with
real training bytes, forced routing, backward and optimizer updates. Exercises warm,
dense, sparse, dense-revisit and empty routes while retaining replay caches. Does
not fit a useful model, run validation or save checkpoints. OOM is reported as a
load-test failure, never used to block a later training command.
"""
import argparse
import json
from pathlib import Path
import traceback

import numpy as np
import torch

from experiments.tools.config import load_config
from experiments.tools.experiment import models, make_optimizer, open_bytes, book_windows
from experiments.tools.input_pipeline import PinnedWindowLoader
from profiling.model_setup import config, runtime
from profiling.training import TrainingProfiler


def stress_phases(rate, hold=80):
    if not 0 < rate <= 1:
        raise ValueError('stress emission rate must be in (0, 1]')
    if hold < 72:
        raise ValueError('hold at least 72 calls to exercise admission/cooldown')
    dense = [(rate, hold)] if rate < 1 else [(.999, hold), (1., hold)]
    return [(.25, 320), *dense, (.1, hold), *dense, (0., 20)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stress-rate', type=float, help='defaults to the model ceiling, or 60%% if unset')
    parser.add_argument('--hold', type=int, default=80)
    args = parser.parse_args()
    c = load_config(args.config) if args.config else config()
    rate = args.stress_rate if args.stress_rate is not None else (c.emission_ceiling or .6)
    if c.emission_ceiling is not None:
        rate = min(rate, c.emission_ceiling)
    schedule = stress_phases(rate, args.hold)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status='starting', config=vars(c), phases=[], effective_stress_rate=rate)
    loader = graph = None
    try:
        torch.set_num_threads(c.cpu_threads)
        torch.manual_seed(c.seed)
        model = next(iter(models(c, torch.device('cuda')).values())).train()
        if not model.gates:
            raise ValueError('routing stress requires a hierarchy model')
        graph = runtime(model, c)
        optimizer = make_optimizer(model, c.lr, c.gate_lr_multiplier,
                                   c.tokenizer_lr_multiplier, weight_decay=c.weight_decay)
        data = open_bytes(c.data, 'train')
        offsets = list(book_windows(c.data, 'train', len(data), c.length, drop_tails=True))
        if len(offsets) < c.batch_size:
            raise ValueError('not enough windows for the requested batch')
        starts = np.random.default_rng(c.seed).permutation(offsets)[:c.batch_size].tolist()
        loader = PinnedWindowLoader(data, c.batch_size, c.length, 'cuda')
        generator = torch.Generator(device='cuda').manual_seed(c.seed+17)
        uniforms = torch.rand(c.batch_size, c.group_size, c.length, device='cuda', generator=generator)
        cap = None
        if c.emission_ceiling is not None:
            cap = uniforms.argsort(-1).argsort(-1) < int(c.length*c.emission_ceiling)
        meter = TrainingProfiler('cuda')
        def step(probability):
            tokens = loader.load(starts)
            masks = uniforms < probability
            if cap is not None:
                masks = masks & cap
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                result = model(tokens, c.group_size, actions=(masks,), stage_backbone=graph)
            result['loss'].backward()
            optimizer.step()
            loss = result['byte_loss'].detach()
            del result
            graph.step_boundary()
            loader.mark_consumed()
            return loss
        for probability, count in schedule:
            report['active_phase'] = dict(rate=probability, steps=count)
            (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
            measurement, last = meter.measure(lambda:step(probability), warmup=0, steps=count)
            row = dict(rate=probability, measurement=measurement, nll=float(last), replay=graph.stats())
            report['phases'].append(row)
            print(json.dumps(row), flush=True)
        report['status'] = 'passed'
    except Exception as error:
        report.update(status='oom' if isinstance(error, torch.OutOfMemoryError) else 'error',
                      error=repr(error), traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        # Only teardown: never retry a failed step or change the requested B/G.
        if loader is not None:
            torch.cuda.synchronize()
            if loader._pending is not None:
                loader.mark_consumed()
            loader.close()
        if graph is not None:
            graph.clear()
        (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    if report['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
