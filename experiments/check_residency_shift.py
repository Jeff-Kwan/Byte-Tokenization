"""Exact-config synthetic routing/optimizer residency stress; not a full run."""
import argparse,json,time,traceback
from pathlib import Path
import numpy as np
import torch
from experiments.experiment import models,make_optimizer,open_bytes,book_windows,cosine_lr,set_learning_rate
from experiments.hierarchy_readiness import runtime
from experiments.input_pipeline import PinnedWindowLoader
from execution import memory_metrics


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--output',required=True)
    p.add_argument('--steps-per-hold',type=int,default=96);p.add_argument('--dense',action='store_true');a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    c=argparse.Namespace(**json.loads(Path(a.config).read_text()));torch.set_num_threads(c.cpu_threads);torch.manual_seed(c.seed)
    report=dict(config=vars(c),status='starting',phases=[],note='Forced independent masks, actual configured AdamW updates; training bytes only. No full-training restart.')
    loader=graph=None;step_no=0;started=time.perf_counter()
    try:
        m=next(iter(models(c,torch.device('cuda')).values()));graph=runtime(m,c)
        opt=make_optimizer(m,c.lr,c.gate_lr_multiplier,c.tokenizer_lr_multiplier,weight_decay=c.weight_decay)
        data=open_bytes(c.data,'train');order=np.random.default_rng(c.seed).permutation(list(book_windows(c.data,'train',len(data),c.length,drop_tails=True)))
        loader=PinnedWindowLoader(data,c.batch_size,c.length,'cuda');gen=torch.Generator(device='cuda').manual_seed(c.seed+17);noise=np.random.default_rng(c.seed+23)
        if a.dense:phases=[('warm20',np.full(320,.2)),('hold60',np.full(80,.6))]
        else:phases=[('warm20',np.full(320,.2)),('ramp20to2',np.linspace(.2,.02,129)[1:]),('hold2',np.full(a.steps_per_hold,.02)),('ramp2to30',np.linspace(.02,.3,193)[1:]),('hold30',np.full(a.steps_per_hold,.3))]
        log=(out/'steps.jsonl').open('w',buffering=1)
        for name,rates in phases:
            report['active_phase']=name;(out/'report.json').write_text(json.dumps(report,indent=2))
            memory_metrics.reset_peak_memory_stats();began=time.perf_counter()
            for rate in rates:
                probability=float(np.clip(rate+noise.normal(0,.002),.001,.99))
                index=(step_no*c.batch_size)%(len(order)//c.batch_size*c.batch_size)
                tokens=loader.load(order[index:index+c.batch_size].tolist())
                masks=torch.rand(c.batch_size,c.group_size,c.length,device='cuda',generator=gen)<probability
                opt.zero_grad(set_to_none=True);step_no+=1
                set_learning_rate(opt,cosine_lr(step_no,len(order)//c.batch_size,c.lr,c.min_lr))
                with torch.autocast('cuda',dtype=torch.bfloat16):r=m(tokens,c.group_size,actions=(masks,),stage_backbone=graph)
                r['loss'].backward();opt.step()
                if step_no==1 or step_no%32==0:
                    log.write(json.dumps(dict(step=step_no,phase=name,forced_probability=probability,nll=float(r['ntp_loss']),residency=graph.residency.stats()))+'\n')
                del r;graph.step_boundary();loader.mark_consumed()
            torch.cuda.synchronize()
            row=dict(name=name,steps=len(rates),elapsed_seconds=time.perf_counter()-began,peak_allocated_GiB=memory_metrics.max_memory_allocated()/2**30,peak_reserved_GiB=memory_metrics.max_memory_reserved()/2**30,replay=graph.stats())
            report['phases'].append(row);print(name,'passed',row['peak_reserved_GiB'],'GiB',flush=True)
        report['status']='passed';graph.clear();loader.close();log.close()
        snapshot=torch.cuda.memory_snapshot()
        report['after_clear']=dict(owner_index_entries=len(graph.residency.owner_tokens),
            private_reserved_bytes=sum(s['total_size'] for s in snapshot if tuple(s['segment_pool_id'])!=(0,0)),
            private_allocated_bytes=sum(s['allocated_size'] for s in snapshot if tuple(s['segment_pool_id'])!=(0,0)))
    except Exception as error:
        report.update(status='warning_oom' if a.dense and isinstance(error,torch.OutOfMemoryError) else 'error',error=repr(error),traceback=traceback.format_exc(),failed_step=step_no)
        if graph:report['replay_at_failure']=graph.stats()
        if torch.cuda.is_initialized():
            snapshot=torch.cuda.memory_snapshot()
            report['allocator_at_failure']=dict(allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved(),free=torch.cuda.mem_get_info()[0],
                private_reserved=sum(s['total_size'] for s in snapshot if tuple(s['segment_pool_id'])!=(0,0)),
                private_allocated=sum(s['allocated_size'] for s in snapshot if tuple(s['segment_pool_id'])!=(0,0)))
        traceback.print_exc()
    report['elapsed_seconds']=time.perf_counter()-started;(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    if report['status'] not in ('passed','warning_oom'):raise SystemExit(1)


if __name__=='__main__':main()
