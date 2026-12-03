"""Random-init PG19 training-step comparison with two global middle layers."""
import argparse
import copy
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from profiling.training import TrainingProfiler
from model.runtime.compiled_baseline import compile_baseline
from experiments.tools.experiment import models, make_optimizer, open_bytes, book_windows
from profiling.model_setup import config, runtime
from experiments.tools.input_pipeline import PinnedWindowLoader
from model.runtime.static_baseline_step import StaticBaselineStep


def build_config(kind, width=128):
    if width < 4 or width % 4:
        raise ValueError('width must be positive and divisible by four heads')
    c = config()
    c.width, c.head_dim = width, width // 4
    c.group_size = 3
    c.scale_integration = 'film'
    c.pooling = 'mean-query-flex'
    c.coarse_width = None
    c.coarse_mixer = 'swa' if kind == 'baseline' else 'global-rope'
    c.layer_mixers = ['swa','global-rope','global-rope','swa'] if kind == 'baseline' else None
    c.layers_per_scale = [[4]] if kind == 'baseline' else [[1, 2]]
    c.layer_widths = [width] * 4 if kind == 'baseline' else None
    c.post_fine_layers = 0 if kind == 'baseline' else 1
    c.compile = c.fused_regions = kind != 'baseline'
    return c


def build_model(c, kind, device):
    _, model = next(iter(models(c, device).items()))
    return model.train()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=['baseline', 'hierarchy'])
    p.add_argument('--output', required=True)
    p.add_argument('--width', type=int, default=128)
    p.add_argument('--steps', type=int, default=500)
    p.add_argument('--trace-steps', type=int, default=10)
    a = p.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    c = build_config(a.model, a.width)
    report = dict(arguments=vars(a), config=vars(c), status='starting',
                  controls='Random init seed5678; B16x16384; bf16; LR0 AdamW executes full updates; varying real PG19 training windows; input included, logging/checkpoints excluded. Outer layers SWA512; middle layers causal Flash SDPA with index RoPE. No fitting.')
    try:
        torch.set_num_threads(1)
        torch.manual_seed(c.seed)
        model = build_model(c, a.model, torch.device('cuda'))
        initial = {n: v.detach().clone() for n, v in model.named_parameters()}
        report['parameters'] = sum(p.numel() for p in model.parameters())
        report['gpu'] = torch.cuda.get_device_name()
        report['torch'] = torch.__version__
        data = open_bytes(c.data, 'train')
        valid = list(book_windows(c.data, 'train', len(data), c.length, drop_tails=True))
        order = np.random.default_rng(c.seed).permutation(valid)
        loader = PinnedWindowLoader(data, c.batch_size, c.length, 'cuda')
        optimizer = make_optimizer(model, 0., c.gate_lr_multiplier,
                                   weight_decay=c.weight_decay,
                                   fused=True if a.model == 'baseline' else None,
                                   capturable=a.model == 'baseline')
        graph = runtime(model, c) if a.model == 'hierarchy' else None
        engine = None
        if a.model == 'baseline':
            tokens = loader.load(order[:c.batch_size].tolist())
            engine = StaticBaselineStep(model, compile_baseline(model, c.length), optimizer, tokens)
            loader.mark_consumed()
        step_number = 0
        unique = []
        meter = TrainingProfiler('cuda')
        tag = meter.region
        if graph is not None:
            for name in ('encode', 'prepare_pool', 'selected', 'reward', 'result', 'layout'):
                value = getattr(graph, name, None)
                if value is not None:
                    setattr(graph, name, meter.wrap(value, name))
        def step(rate=None):
            nonlocal step_number
            offset = step_number * c.batch_size
            step_number += 1
            with tag('input'):
                tokens = loader.load(order[offset:offset+c.batch_size].tolist())
            if engine is not None:
                with tag('complete_step_replay'):
                    result = engine(tokens)
            else:
                actions = None if rate is None else (torch.rand(c.batch_size, c.group_size, c.length, device='cuda') < rate,)
                optimizer.zero_grad(set_to_none=True)
                with tag('forward'), torch.autocast('cuda', dtype=torch.bfloat16):
                    result = model(tokens, c.group_size, actions=actions, stage_backbone=graph)
                with tag('backward'):
                    result['loss'].backward()
                with tag('optimizer'):
                    optimizer.step()
                if rate is None:
                    unique.append(result['unique_routes'])
            loss = result['byte_loss'].detach()
            del result
            if graph:
                graph.step_boundary()
            loader.mark_consumed()
            return loss
        began = time.perf_counter()
        # Complete warmup before taking the scheduler-counter baseline.
        for _ in range(320):
            last = step()
        torch.cuda.synchronize()
        report['warmup_seconds'] = time.perf_counter()-began
        unique.clear()
        before = copy.deepcopy(graph.stats()) if graph else None
        measurement, last = meter.measure(
            step, warmup=0, steps=a.steps, trace_steps=a.trace_steps,
            trace_path=out/'trace.json' if a.trace_steps else None, utilization=True)
        report.update(measurement=measurement,
                      mean_ms=measurement['wall_ms_per_step'],
                      median_ms=measurement['stream']['median_ms'],
                      p95_ms=measurement['stream']['p95_ms'],
                      gpu_utilization=measurement['gpu_utilization'],
                      peak_allocated_GiB=measurement['peak_allocated_bytes']/2**30,
                      peak_reserved_GiB=measurement['peak_reserved_bytes']/2**30,
                      last_nll=float(last), replay_before=before,
                      replay_after=graph.stats() if graph else None,
                      mean_unique_routes=sum(unique)/len(unique)/c.batch_size if unique else None)
        assert all(torch.equal(initial[n],v) for n,v in model.named_parameters()), 'random-init weights changed'
        report.update(status='passed', weights_unchanged=True)
        loader.close()
    except Exception as error:
        report.update(status='oom' if isinstance(error,torch.OutOfMemoryError) else 'error',
                      error=repr(error), traceback=traceback.format_exc())
        print(traceback.format_exc(), flush=True)
    finally:
        (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('config','replay_before','replay_after','phases')}), flush=True)
    if report['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
