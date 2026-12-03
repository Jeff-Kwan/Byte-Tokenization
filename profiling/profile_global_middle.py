"""Fixed-weight PG19 training-step measurements using the production runtime."""
import argparse
from contextlib import ExitStack
import copy
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from profiling.training import TrainingProfiler
from model.runtime.execution import TrainingExecution
from experiments.tools.model_factory import models
from experiments.tools.optimizer import make_training_optimizer, optimizer_step
from experiments.tools.config import load_config, pg19_config
from experiments.data import open_bytes, training_windows
from experiments.tools.input_pipeline import PinnedWindowLoader


def build_config(kind, width=128):
    if width < 4 or width % 4:
        raise ValueError('width must be positive and divisible by four heads')
    c = pg19_config()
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
    c.compile_whole_baseline = c.cuda_graph_train_step = kind == 'baseline'
    c.cuda_graph_backbone = c.cuda_graph_selected = c.cuda_graph_reward = kind == 'hierarchy'
    return c


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=['baseline', 'hierarchy'])
    p.add_argument('--output', required=True)
    p.add_argument('--config', help='profile a saved config instead of the default architecture')
    p.add_argument('--checkpoint', help='load a named-model weights.pt instead of random initialization')
    p.add_argument('--width', type=int, default=128)
    p.add_argument('--steps', type=int, default=500)
    p.add_argument('--trace-steps', type=int, default=10)
    a = p.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    c = load_config(a.config) if a.config else build_config(a.model, a.width)
    if len(c.layers_per_scale) != 1:
        raise ValueError('exactly one model specification is required')
    report = dict(arguments=vars(a), config=vars(c), status='starting',
                  controls='Fixed checkpoint weights or random initialization at configured B/T/G; bf16; LR0 AdamW executes full updates on varying real PG19 training windows. Input included; logging/checkpoints/validation excluded.')
    try:
        with ExitStack() as resources:
            if c.cpu_threads is not None:
                torch.set_num_threads(c.cpu_threads)
            torch.manual_seed(c.seed)
            name, model = next(iter(models(c, torch.device('cuda')).items()))
            model.train()
            if a.checkpoint:
                saved = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
                model.load_state_dict(saved[name])
                del saved
            initial = {n: v.detach().clone() for n, v in model.named_parameters()}
            report['parameters'] = sum(p.numel() for p in model.parameters())
            report['gpu'] = torch.cuda.get_device_name()
            report['torch'] = torch.__version__
            data = open_bytes(c.data, 'train')
            lengths, _ = training_windows(c, data)
            valid = [start for start, length in lengths.items() if length == c.length] if lengths is not None else list(range(0, len(data)-c.length+1, c.length))
            order = np.random.default_rng(c.seed).permutation(valid)
            loader = resources.enter_context(PinnedWindowLoader(data, c.batch_size, c.length, 'cuda'))
            optimizer = make_training_optimizer(model, c, lr=0.)
            execution = TrainingExecution(model, optimizer, c)
            resources.callback(execution.close)
            graph = execution.backbone
            step_number = 0
            unique_sum = torch.zeros((),device='cuda',dtype=torch.float64)
            unique_count = 0
            meter = TrainingProfiler('cuda')
            tag = meter.region
            if graph is not None:
                for name in ('encode', 'prepare_pool', 'selected', 'reward', 'result', 'layout'):
                    value = getattr(graph, name, None)
                    if value is not None:
                        setattr(graph, name, meter.wrap(value, name))
            def step():
                nonlocal step_number, unique_count
                offset = step_number * c.batch_size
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
                    if model.gates:
                        unique_sum.add_(result['unique_routes'])
                        unique_count += 1
                loss = result['byte_loss'].detach()
                del result
                execution.finish_step()
                loader.mark_consumed()
                return loss
            began = time.perf_counter()
            # Complete warmup before taking the scheduler-counter baseline.
            for _ in range(320):
                last = step()
            torch.cuda.synchronize()
            report['warmup_seconds'] = time.perf_counter()-began
            unique_sum.zero_(); unique_count = 0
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
                          mean_unique_routes=float(unique_sum)/unique_count/c.batch_size if unique_count else None)
            assert all(torch.equal(initial[n],v) for n,v in model.named_parameters()), 'fixed profiling weights changed'
            report.update(status='passed', weights_unchanged=True)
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
