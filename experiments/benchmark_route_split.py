"""Paired same-process audit of deduplication and one-route NTP execution."""
import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch

from experiments.backbone_graph import AttentionBackboneGraphs
from experiments.experiment import make_optimizer
from model.attention_hierarchy import AttentionHierarchy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--unique-routes', type=int, choices=(1, 2, 4, 8), required=True)
    p.add_argument('--pairs', type=int, default=60)
    p.add_argument('--routing-replay', action='store_true')
    p.add_argument('--trace', action='store_true')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1234)
    model = AttentionHierarchy((2, 2), dim=64, heads=2, window=128,
                               init_emit_prob=.25, routing_decay=.999).cuda().train()
    model.deduplicate_routes = True
    model.single_route_ntp = True
    model.compile_byte_objective()
    graph = AttentionBackboneGraphs(model, 2, reward_replay=True, routing_replay=args.routing_replay)
    reward = graph.reward
    optimizer = make_optimizer(model, 0., 1.)
    tokens = torch.randint(256, (8, 32768), device='cuda')
    samples = torch.rand(8, args.unique_routes, 32768, device='cuda') < .25
    masks = samples[:, torch.arange(8, device='cuda') % args.unique_routes]
    arms = ('dedup', 'split', 'split-reward-replay')

    def step(arm):
        model.single_route_ntp = arm != 'dedup'
        graph.reward = reward if arm == 'split-reward-replay' else None
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            result = model(tokens, 8, actions=(masks,), stage_backbone=graph)
        result['loss'].backward()
        optimizer.step()

    for _ in range(12):
        for arm in arms:
            step(arm)
    torch.cuda.synchronize()
    timings = {arm: [] for arm in arms}
    rng = random.Random(1234)
    for _ in range(args.pairs):
        order = list(arms)
        rng.shuffle(order)
        for arm in order:
            torch.cuda.synchronize()
            start = time.perf_counter()
            step(arm)
            torch.cuda.synchronize()
            timings[arm].append((time.perf_counter()-start)*1e3)
    report = dict(routing_replay=args.routing_replay, unique_routes=args.unique_routes, batch=8, length=32768, group=8,
                  pairs=args.pairs, warmup_rounds=12, arms={},
                  training_graph_counts=[len(g) for g in graph._graphs],
                  reward_graph_count=len(reward.graphs),
                  routing_graph_count=len(graph.routing.graphs) if graph.routing else 0)
    for arm in arms:
        samples = timings[arm]
        report['arms'][arm] = dict(ms=statistics.median(samples), min_ms=min(samples),
                                   max_ms=max(samples), timings_ms=samples)
        if args.trace:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                   torch.profiler.ProfilerActivity.CUDA]) as prof:
                step(arm)
                torch.cuda.synchronize()
            path = out/f'{arm}-trace.json'
            prof.export_chrome_trace(str(path))
            events = json.loads(path.read_text())['traceEvents']
            kernels = [e for e in events if e.get('cat') == 'kernel' and 'dur' in e]
            report['arms'][arm]['profile_kernel_ms'] = sum(e['dur'] for e in kernels)/1000
            report['arms'][arm]['profile_kernel_count'] = len(kernels)
    graph.reward = reward
    graph.clear()
    (out/'paired.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
