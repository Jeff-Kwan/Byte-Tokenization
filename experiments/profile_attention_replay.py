"""Matched full optimizer-step timing of attention-stage replay on/off."""
import argparse
import json
import statistics
import time
from pathlib import Path
import torch
from experiments.backbone_graph import AttentionBackboneGraphs
from experiments.microbatch import backward_microbatch
from model.attention_hierarchy import AttentionHierarchy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['wikitext', 'pg19'], default='wikitext')
    p.add_argument('--layout', choices=['baseline', 'hierarchy'], default='hierarchy')
    p.add_argument('--replay', action='store_true')
    p.add_argument('--full-emission', action='store_true')
    p.add_argument('--output', default='runs/profile-swa-replay')
    args = p.parse_args()
    torch.manual_seed(1234)
    pg = args.dataset == 'pg19'
    hierarchy = args.layout == 'hierarchy'
    batch, length = (8, 32768) if pg else (32, 2048)
    micro = 4 if pg and hierarchy else batch
    probability = .25 if pg else .5
    m = AttentionHierarchy((1,1) if hierarchy else (2,), init_emit_prob=probability,
        routing_decay=.999 if pg else .95, efficiency_normalization='sign-mass').cuda()
    m.compile_byte_objective()
    graphs = AttentionBackboneGraphs(m, 2) if args.replay else None
    # LR zero freezes weights, giving on/off profiles identical sampled workloads.
    optimizer = torch.optim.AdamW(m.parameters(), lr=0.)
    tokens = torch.randint(256, (batch,length), device='cuda')
    masks = torch.rand(batch,8,length,device='cuda') < probability
    def step():
        optimizer.zero_grad(set_to_none=True)
        for start in range(0, batch, micro):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                result = m(tokens[start:start+micro], 8,
                           actions=(masks[start:start+micro],) if hierarchy else None,
                           stage_backbone=graphs)
            backward_microbatch(result['loss'], m, weight=micro/batch,
                                more_microbatches=start+micro < batch)
        optimizer.step()
        return result
    result = dict(dataset=args.dataset,layout=args.layout,replay=args.replay,
                  batch=batch,length=length,microbatch=micro,group=8 if hierarchy else 1,
                  full_emission=args.full_emission)
    try:
        start=time.perf_counter()
        for _ in range(4): step()
        if args.full_emission:
            masks.fill_(True)
            for _ in range(4): step()
        torch.cuda.synchronize()
        result['warmup_seconds']=time.perf_counter()-start
        torch.cuda.reset_peak_memory_stats()
        timings=[]
        for _ in range(12):
            torch.cuda.synchronize();start=time.perf_counter();r=step();torch.cuda.synchronize()
            timings.append((time.perf_counter()-start)*1000)
        result.update(ms=statistics.median(timings),min_ms=min(timings),max_ms=max(timings),
                      peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                      peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                      loss=float(r['loss'].detach()), graph_counts=[len(g) for g in graphs._graphs] if graphs else [])
    except torch.OutOfMemoryError as e:
        result.update(error='OOM',detail=str(e))
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    name=f'{args.dataset}-{args.layout}-replay{int(args.replay)}-full{int(args.full_emission)}'
    (out/f'{name}.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
