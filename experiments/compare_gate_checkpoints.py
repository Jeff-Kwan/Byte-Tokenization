"""Matched-window gate diagnostics for linear, MLP and soft-normalized MLP checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from experiments.experiment import models, open_bytes, windows, autocast


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True)
    p.add_argument('--runs',nargs='+',required=True)
    p.add_argument('--steps',nargs='+',type=int,default=[500,1000])
    p.add_argument('--output',required=True)
    args=p.parse_args();output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    manifest=json.loads(Path(args.manifest).read_text());device=torch.device('cuda')
    report=dict(manifest=args.manifest,manifest_sha256=sha(args.manifest),
                starts=manifest['starts'],length=manifest['length'],split=manifest['split'],
                precision='bf16 forward; float64 probability/entropy statistics',results=[])
    torch.set_num_threads(1)
    for run in args.runs:
        root=Path(run);config=argparse.Namespace(**json.loads((root/'config.json').read_text()));config.compile=False
        instances=models(config,device)
        if len(instances)!=1:raise ValueError('Expected one model per run')
        name,model=next(iter(instances.items()));model.eval();data=open_bytes(config.data,manifest['split'])
        for step in args.steps:
            checkpoint=root/f'weights-step-{step}.pt'
            model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True)[name])
            gate=model.gates[0];head=gate if isinstance(gate,torch.nn.Linear) else gate[-1]
            stats=[]
            with torch.no_grad():
                for start in manifest['starts']:
                    tokens=windows(data,[start],manifest['length'],device)
                    with autocast(device):
                        fine=model.stages[0](model.embedding(tokens))[:,None]
                        z=gate(fine).squeeze(-1).float()
                        v=fine if isinstance(gate,torch.nn.Linear) else gate[:-1](fine)
                    prob=z.double().sigmoid();a=z.double().abs()
                    entropy=torch.nn.functional.softplus(-a)+a*torch.sigmoid(-a)
                    values=dict(mean_abs_logit=z.abs().mean(),fine_norm=fine.float().norm(dim=-1).mean(),
                                head_input_norm=v.float().norm(dim=-1).mean(),emission_rate=prob.mean(),
                                threshold_emission=(z>=0).float().mean(),confident_fraction=(a>4.59511985).double().mean(),
                                entropy_nats=entropy.mean(),pairwise_disagreement=(2*prob*(1-prob)).mean())
                    stats.append({key:float(value) for key,value in values.items()})
            raw_norm=float(head.weight.detach().norm());limit=getattr(head,'limit',None)
            row=dict(run=run,gate=config.emission_gate,step=step,checkpoint_sha256=sha(checkpoint),
                     config_sha256=sha(root/'config.json'),bias=float(head.bias.detach()),weight_norm=raw_norm,
                     effective_weight_norm=raw_norm/(1+raw_norm**2/limit**2)**.5 if limit else raw_norm,
                     **{key:sum(s[key] for s in stats)/len(stats) for key in stats[0]})
            report['results'].append(row);print(json.dumps(row),flush=True)
        del instances,model,gate,head
    report['source_sha256']={str(p):sha(p) for p in [Path(__file__),Path('model/emission.py')]}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
