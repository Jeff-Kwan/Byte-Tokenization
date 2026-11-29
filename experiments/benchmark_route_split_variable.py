"""Measure changing real-data route shapes at fixed weights and predefined samples."""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from experiments.backbone_graph import AttentionBackboneGraphs
from experiments.experiment import make_optimizer, models


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--empty-allocator-cache', action='store_true')
    p.add_argument('--cpu-threads', type=int)
    p.add_argument('--input-mode', choices=['resident', 'cpu-cast', 'gpu-cast'], default='resident')
    p.add_argument('--arm', choices=['original', 'dedup', 'split', 'bucketed-split'], required=True)
    p.add_argument('--run', default='runs/pg19-t8/hier-2-2-uniform-t8-single-ntp-dedup-diagnostic')
    p.add_argument('--samples', default='runs/profile-single-route-ntp/variable/batches.pt')
    p.add_argument('--coarse-replay-delay', type=int, default=256)
    p.add_argument('--passes', type=int, default=2)
    p.add_argument('--coarse-bucket-size', type=int, default=4096)
    p.add_argument('--reward-graph-cache-gib', type=float, default=16.)
    p.add_argument('--reward-graph-cache', type=int, default=16)
    p.add_argument('--output', default='runs/profile-single-route-ntp/variable')
    args = p.parse_args()
    if args.cpu_threads is not None:
        torch.set_num_threads(args.cpu_threads)
    root = Path(args.run)
    config = argparse.Namespace(**json.loads((root/'config.json').read_text()))
    config.compile = True
    config.deduplicate_routes = args.arm != 'original'
    config.single_route_ntp = args.arm in ('split', 'bucketed-split')
    torch.manual_seed(config.seed)
    model = models(config, torch.device('cuda'))['2-2'].train()
    model.load_state_dict(torch.load(root/'weights-step-1000.pt', map_location='cuda', weights_only=True)['2-2'])
    bucketed = args.arm == 'bucketed-split'
    graphs = AttentionBackboneGraphs(
        model, 2, reward_replay=config.single_route_ntp, routing_replay=args.arm != 'original',
        coarse_bucket_size=args.coarse_bucket_size if bucketed else 128,
        reward_cache=args.reward_graph_cache if bucketed else 2, bucket_reward_rows=bucketed, reward_cache_gib=args.reward_graph_cache_gib if bucketed else None,
        coarse_admission_delay=args.coarse_replay_delay if bucketed else 0)
    optimizer = make_optimizer(model, 0., config.gate_lr_multiplier)
    sample = torch.load(args.samples, weights_only=True)
    batches = [(tokens.to(device='cuda', dtype=torch.long) if args.input_mode == 'resident' else tokens,
                masks.cuda()) for tokens, masks in sample['batches']]

    def step(tokens, masks):
        if args.input_mode == 'cpu-cast':
            tokens = tokens.to(device='cuda', dtype=torch.long)
        elif args.input_mode == 'gpu-cast':
            tokens = tokens.to(device='cuda').long()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            result = model(tokens, 8, actions=(masks,), stage_backbone=graphs)
        result['loss'].backward()
        optimizer.step()
        return result

    start = time.perf_counter()
    warmup_rounds = (args.coarse_replay_delay // len(batches) + 1) if bucketed else 1
    for _ in range(warmup_rounds):
        for batch in batches:
            step(*batch)
    torch.cuda.synchronize()
    warmup = time.perf_counter()-start
    before = graphs.stats()
    if args.empty_allocator_cache:
        torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(args.passes):
        for batch in batches:
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = step(*batch)
            torch.cuda.synchronize()
            times.append((time.perf_counter()-start)*1000)
    report = dict(arm=args.arm, input_mode=args.input_mode, cpu_threads=torch.get_num_threads(), empty_allocator_cache=args.empty_allocator_cache, batch=8, length=32768, group=8, samples=args.samples,
                  checkpoint=str(root/'weights-step-1000.pt'), warmup_seconds=warmup,
                  coarse_bucket_size=graphs.coarse_bucket_size,
                  mean_ms=statistics.mean(times), median_ms=statistics.median(times),
                  min_ms=min(times), max_ms=max(times), timings_ms=times,
                  warm_cache=before, final_cache=graphs.stats(),
                  peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                  peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                  byte_nll=result['byte_loss'].item())
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out/f'{args.arm}.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)
    del result
    graphs.clear()


if __name__ == '__main__':
    main()
