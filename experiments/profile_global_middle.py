"""Random-init PG19 training-step comparison with two global middle layers."""
from execution import memory_metrics

import argparse
import copy
import json
import statistics
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from experiments.profiling import NvmlSampler, window_average
from experiments.compiled_baseline import compile_baseline
from experiments.experiment import models, make_optimizer, open_bytes, book_windows
from experiments.hierarchy_readiness import config, runtime
from experiments.input_pipeline import PinnedWindowLoader
from experiments.static_baseline_step import StaticBaselineStep
from model.global_attention import GlobalAttention
from experiments.memory_preflight import stress_phases, failure_status,finish_failed_input


def build_config(kind, width=128):
    if width < 4 or width % 4:
        raise ValueError('width must be positive and divisible by four heads')
    c = config()
    c.width, c.head_dim = width, width // 4
    c.group_size = 3
    c.scale_integration = 'film'
    c.pooling = 'mean-query-flex'
    c.coarse_width = None
    c.coarse_mixer = 'swa'
    c.layers_per_scale = [[4]] if kind == 'baseline' else [[1, 2]]
    c.layer_widths = [width] * 4 if kind == 'baseline' else None
    c.post_fine_layers = 0 if kind == 'baseline' else 1
    c.compile = c.fused_regions = kind != 'baseline'
    return c


def build_model(c, kind, device):
    _, model = next(iter(models(c, device).items()))
    middle = list(model.stages[0])[1:3] if kind == 'baseline' else list(model.stages[1])
    assert len(middle) == 2
    for block in middle:
        old = block.attention
        with torch.random.fork_rng(devices=[]):
            attention = GlobalAttention(c.width, 4, 'rope', backend='flash').to(device)
        attention.qkv.load_state_dict(old.qkv.state_dict())
        attention.out.load_state_dict(old.out.state_dict())
        block.attention = attention
    return model.train()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=['baseline', 'hierarchy'])
    p.add_argument('--check', choices=['profile', 'preflight'], default='profile')
    p.add_argument('--output', required=True)
    p.add_argument('--width', type=int, default=128)
    p.add_argument('--legacy-execution',action='store_true',help='matched control before preparation/block compilation and borrowed replay inputs')
    p.add_argument('--stress-after',action='store_true',help='after timing, advisory 60%/10%/60% replay stress with warmed buffers')
    p.add_argument('--stress-rate', type=float, default=.6,
                   help='advisory preflight emission rate; 1 also tests near-full distinct routes')
    p.add_argument('--steps', type=int, default=500)
    p.add_argument('--trace-steps', type=int, default=10)
    a = p.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    c = build_config(a.model, a.width)
    report = dict(arguments=vars(a), config=vars(c), status='starting',
                  controls='Random init seed5678; B16x16384; bf16; LR0 AdamW executes full updates; varying real PG19 training windows; input included, logging/checkpoints excluded. Outer layers SWA512; middle layers causal Flash SDPA with index RoPE. No fitting.')
    sampler = None
    try:
        torch.set_num_threads(1)
        torch.manual_seed(c.seed)
        model = build_model(c, a.model, torch.device('cuda'))
        if a.legacy_execution:
            for module in model.modules():
                if hasattr(module,'whole_byte_compile'):module.whole_byte_compile=False
                if hasattr(module,'compile_preparation'):module.compile_preparation=False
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
        if graph and a.legacy_execution:graph.upstream.shared_replay_inputs=False
        engine = None
        if a.model == 'baseline':
            if a.check != 'profile':
                raise ValueError('preflight is for hierarchy')
            tokens = loader.load(order[:c.batch_size].tolist())
            engine = StaticBaselineStep(model, compile_baseline(model, c.length), optimizer, tokens)
            loader.mark_consumed()
        step_number = 0
        unique = []
        tracing = False
        from contextlib import nullcontext
        def tag(name):
            return torch.profiler.record_function(name) if tracing else nullcontext()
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
        if a.check == 'preflight':
            report['phases'] = []
            for rate, count in stress_phases(a.stress_rate):
                report['active_phase'] = dict(rate=rate, steps=count)
                (out/'report.json').write_text(json.dumps(report, indent=2))
                memory_metrics.reset_peak_memory_stats()
                for _ in range(count):
                    last = step(rate)
                torch.cuda.synchronize()
                row = dict(rate=rate, steps=count, nll=float(last),
                           allocated_GiB=memory_metrics.max_memory_allocated()/2**30,
                           reserved_GiB=memory_metrics.max_memory_reserved()/2**30,
                           replay=graph.stats())
                report['phases'].append(row)
                print(json.dumps({k:v for k,v in row.items() if k != 'replay'}), flush=True)
        else:
            for _ in range(320):
                last = step()
            torch.cuda.synchronize()
            report['warmup_seconds'] = time.perf_counter()-began
            unique.clear()
            before = copy.deepcopy(graph.stats()) if graph else None
            sampler = NvmlSampler(interval=.05)
            sampler.start()
            memory_metrics.reset_peak_memory_stats()
            events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(a.steps)]
            began = time.perf_counter()
            for start, end in events:
                start.record()
                last = step()
                end.record()
            torch.cuda.synchronize()
            ended = time.perf_counter()
            sampler.close()
            ms = [s.elapsed_time(e) for s,e in events]
            report.update(mean_ms=(ended-began)*1000/a.steps, median_ms=statistics.median(ms),
                          p95_ms=float(np.quantile(ms,.95)), gpu_utilization=window_average(sampler.samples,began,ended),
                          peak_allocated_GiB=memory_metrics.max_memory_allocated()/2**30,
                          peak_reserved_GiB=memory_metrics.max_memory_reserved()/2**30,
                          last_nll=float(last), replay_before=before, replay_after=graph.stats() if graph else None,
                          mean_unique_routes=sum(unique)/len(unique)/c.batch_size if unique else None)
            sampler = None
            if a.trace_steps:
                tracing = True
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                    for _ in range(a.trace_steps):
                        step()
                prof.export_chrome_trace(str(out/'trace.json'))
                (out/'gpu.txt').write_text(prof.key_averages().table(sort_by='self_device_time_total',row_limit=30))
            if a.stress_after and graph:
                report['stress_phases']=[]
                try:
                    for rate in [.6,.1,.6]:
                        report['stress_active_rate']=rate
                        memory_metrics.reset_peak_memory_stats()
                        for _ in range(80):step(rate)
                        torch.cuda.synchronize()
                        row=dict(rate=rate,steps=80,peak_reserved_GiB=memory_metrics.max_memory_reserved()/2**30,
                                 replay=graph.stats())
                        report['stress_phases'].append(row)
                        print(json.dumps({k:v for k,v in row.items() if k!='replay'}),flush=True)
                    report['stress_status']='passed'
                except torch.OutOfMemoryError as error:
                    report['stress_status']='warning_oom'
                    report['stress_error']=repr(error)
                    print('Advisory stress OOM:',repr(error),flush=True)
                    finish_failed_input(loader)
        assert all(torch.equal(initial[n],v) for n,v in model.named_parameters()), 'random-init weights changed'
        report.update(status='passed', weights_unchanged=True)
        loader.close()
    except Exception as error:
        report.update(status=failure_status(error, a.check),
                      error=repr(error), traceback=traceback.format_exc())
        if report['status'] == 'warning_oom':
            report['warning'] = 'Advisory memory-headroom check failed; not a launch blocker. Actual training OOMs remain errors.'
        print(traceback.format_exc(), flush=True)
    finally:
        if sampler:
            sampler.close()
        (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('config','replay_before','replay_after','phases')}), flush=True)
    if report['status'] not in ('passed', 'warning_oom'):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
