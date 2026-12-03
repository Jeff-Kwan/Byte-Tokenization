"""Replay saved pooling-preparation inputs and cotangents, including under memcheck."""
import argparse
import json
from contextlib import contextmanager
from pathlib import Path
import time
import torch
from scripts.development.check_replay_region import restore_tree
from experiments.region_graph import PreparationRegion,capture_region


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--native',action='store_true',help='ordinary compiled preparation instead of graph replay')
    p.add_argument('--repeat',type=int,default=3)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    snapshot=torch.load(a.snapshot,map_location='cpu',weights_only=False)
    torch.set_num_threads(1)
    log=(a.output/'phases.jsonl').open('x',buffering=1)
    report=dict(status='starting',mode='native' if a.native else 'replay')
    def event(phase,**fields):
        log.write(json.dumps(dict(time=time.time(),phase=phase,**fields))+'\n')
    @contextmanager
    def phase(name):
        report['phase']=name;event(name+'/begin')
        yield
        torch.cuda.synchronize();event(name+'/complete')
    try:
        from experiments.experiment import models
        c=argparse.Namespace(**snapshot['config'])
        with phase('restore'):
            model=next(iter(models(c,'cuda').values())).train()
            region=PreparationRegion(model.pooling[0])
            region.load_state_dict(snapshot['module_state'])
            inputs=restore_tree(snapshot['inputs'],'cuda');grads=restore_tree(snapshot['grads'],'cuda')
        event('inputs',input_shapes=[list(x.shape) for x in inputs],
              grad_shapes=[list(x.shape) if x is not None else None for x in grads],
              grad_strides=[list(x.stride()) if x is not None else None for x in grads])
        function=region
        if not a.native:
            with phase('capture'):function=capture_region(region,inputs)
        for i in range(a.repeat):
            region.zero_grad(set_to_none=True)
            for x in inputs:x.grad=None
            with torch.autocast('cuda',dtype=torch.bfloat16):
                with phase(f'forward-{i}'):outputs=function(*inputs)
            with phase(f'backward-{i}'):torch.autograd.backward(outputs,grads)
            del outputs
        report['status']='passed'
    except BaseException as error:
        import traceback
        report.update(status='failed',error=repr(error),traceback=traceback.format_exc());raise
    finally:
        (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');log.close()


if __name__=='__main__':main()
