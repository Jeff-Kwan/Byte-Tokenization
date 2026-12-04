"""Measure configured training setup, compilation, steps and VRAM in one run.

Run directly: python -m diagnostics.measure_training --config CONFIG --output DIR.
Uses the shared model factory/runtime; never launched by training or preflight.
Weights stay fixed at LR0 while full forward/backward/AdamW execution runs.
"""
import time
_PROCESS_STARTED_AT=time.perf_counter()
import argparse
from contextlib import ExitStack
import json
import traceback
from pathlib import Path

import numpy as np
import torch

from profiling.training import TrainingProfiler
from model.runtime.execution import TrainingExecution
from experiments.tools.model_factory import models
from experiments.tools.optimizer import make_training_optimizer, optimizer_step
from experiments.tools.config import load_config
from experiments.data import open_bytes, training_windows
from experiments.tools.input_pipeline import PinnedWindowLoader


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--config', required=True, help='saved training config containing exactly one model')
    p.add_argument('--checkpoint', help='load a named-model weights.pt instead of random initialization')
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--setup-memory',action='store_true',help='collect detailed setup cache-release snapshots')
    p.add_argument('--steps', type=int, default=500)
    p.add_argument('--trace-steps', type=int, default=0)
    a = p.parse_args()
    if a.warmup < 0 or a.steps < 1 or a.trace_steps < 0:p.error('warmup/trace steps must be nonnegative and steps positive')
    out = Path(a.output)
    c = load_config(a.config)
    if len(c.layers_per_scale) != 1:
        raise ValueError('exactly one model specification is required')
    out.mkdir(parents=True, exist_ok=False)
    report = dict(arguments=vars(a), config=vars(c), status='starting',
                  controls='Fixed checkpoint weights or random initialization at configured B/T/G; bf16; LR0 AdamW executes full updates on configured real training windows. Input included; logging/checkpoints/validation excluded.')
    try:
        with ExitStack() as resources:
            meter=resources.enter_context(TrainingProfiler(
                'cuda',started_at=_PROCESS_STARTED_AT,setup_memory=a.setup_memory))
            if c.cpu_threads is not None:
                torch.set_num_threads(c.cpu_threads)
            torch.manual_seed(c.seed)
            with meter.region('model_setup'):
                name, model = next(iter(models(c, torch.device('cuda')).items()))
                model.train()
            if a.checkpoint:
                saved = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
                model.load_state_dict(saved[name])
                del saved
            initial = {n: v.detach().cpu().clone() for n, v in model.named_parameters()}
            report['model'] = name
            report['parameters'] = sum(p.numel() for p in model.parameters())
            report['gpu'] = torch.cuda.get_device_name()
            report['torch'] = torch.__version__
            with meter.region('data_setup'):
                data = open_bytes(c.data, 'train')
                lengths, _ = training_windows(c, data)
                valid = [start for start, length in lengths.items() if length == c.length] if lengths is not None else list(range(0, len(data)-c.length+1, c.length))
                if len(valid) < c.batch_size:
                    raise ValueError('not enough complete training windows for the configured batch')
                order = np.random.default_rng(c.seed).permutation(valid)
                batches = len(order) // c.batch_size
            loader = resources.enter_context(PinnedWindowLoader(data, c.batch_size, c.length, 'cuda'))
            with meter.region('runtime_setup'):
                optimizer = make_training_optimizer(model, c, lr=0.)
                execution = TrainingExecution(model, optimizer, c)
            resources.callback(execution.close)
            graph = execution.backbone
            step_number = 0
            tag = meter.region
            if graph is not None:
                for region_name in ('encode', 'prepare_pool', 'selected', 'reward', 'result', 'layout'):
                    value = getattr(graph, region_name, None)
                    if value is not None:
                        setattr(graph, region_name, meter.wrap(value, region_name))
            def step():
                nonlocal step_number
                offset = (step_number % batches) * c.batch_size
                step_number += 1
                with tag('input'):
                    tokens = loader.load(order[offset:offset+c.batch_size].tolist())
                if execution.static_step is None:
                    optimizer.zero_grad(set_to_none=True)
                with tag('forward'), torch.autocast('cuda',dtype=torch.bfloat16):
                    result = execution(tokens)
                if not execution.full_step:
                    with tag('backward'):
                        result['loss'].backward()
                    with tag('optimizer'):
                        optimizer_step(model, optimizer, c.max_grad_norm)
                loss = result['byte_loss'].detach()
                del result
                execution.finish_step()
                loader.mark_consumed()
                return loss
            def ready():
                if graph is None:return not execution.full_step or execution.static_step is not None
                return bool(graph.residency.execution) and all(v[0]=='replay' for v in graph.residency.execution.values())
            measurement, last = meter.measure(
                step, warmup=a.warmup, steps=a.steps, trace_steps=a.trace_steps,
                trace_path=out/'trace.json' if a.trace_steps else None, utilization=True,
                ready=ready,state=graph.stats if graph else None)
            report['warmup_seconds']=measurement['warmup_seconds']
            report.update(measurement=measurement,
                          mean_ms=measurement['wall_ms_per_step'],
                          median_ms=measurement['stream']['median_ms'],
                          p95_ms=measurement['stream']['p95_ms'],
                          gpu_utilization=measurement['gpu_utilization'],
                          peak_allocated_GiB=measurement['peak_allocated_bytes']/2**30,
                          peak_reserved_GiB=measurement['peak_reserved_bytes']/2**30,
                          last_nll=float(last), replay_before=measurement['state_before'],
                          replay_after=measurement['state_after'])
            assert bool(torch.isfinite(last)), 'nonfinite final byte NLL'
            assert all(torch.equal(initial[n],v.detach().cpu()) for n,v in model.named_parameters()), 'fixed profiling weights changed'
            report.update(status='passed', weights_unchanged=True)
    except Exception as error:
        report.update(status='oom' if isinstance(error,torch.OutOfMemoryError) else 'error',
                      error=repr(error), traceback=traceback.format_exc())
        print(traceback.format_exc(), flush=True)
    finally:
        (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('status','model','mean_ms','median_ms','p95_ms','gpu_utilization','peak_allocated_GiB','peak_reserved_GiB','error') if k in report}), flush=True)
    if report['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
