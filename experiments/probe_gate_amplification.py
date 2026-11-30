"""Compare gate amplification on identical windows without sampling or training."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from experiments.experiment import models, open_bytes, windows, autocast


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def measure(model, data, starts, length, device):
    gate=model.gates[0]
    totals={}
    with torch.no_grad():
        for start in starts:
            tokens=windows(data,[start],length,device)
            with autocast(device):
                fine=model.stages[0](model.embedding(tokens))[:,None]
                normalized=gate[0](fine)
                preactivation=gate[1](normalized)
                hidden=gate[2](preactivation)
                logits=gate[3](hidden).squeeze(-1).float()
            h=hidden.float();w=gate[3].weight.float().flatten()
            dot=(h*w).sum(-1)
            metrics=dict(fine_norm=fine.float().norm(dim=-1).mean(),
                         normalized_norm=normalized.float().norm(dim=-1).mean(),
                         preactivation_norm=preactivation.float().norm(dim=-1).mean(),
                         gate_hidden_norm=h.norm(dim=-1).mean(),
                         mean_abs_logit=logits.abs().mean(),
                         mean_abs_head_dot=dot.abs().mean(),
                         mean_abs_alignment=(dot.abs()/(h.norm(dim=-1)*w.norm()).clamp_min(1e-30)).mean(),
                         confident_fraction=(logits.abs()>4.59511985).float().mean(),
                         emission_probability=logits.double().sigmoid().mean())
            for key,value in metrics.items():totals[key]=totals.get(key,0.)+float(value)
    result={key:value/len(starts) for key,value in totals.items()}
    result.update(gate_norm_scale=float(gate[0].weight.norm()),
                  input_weight_norm=float(gate[1].weight.norm()),input_bias_norm=float(gate[1].bias.norm()),
                  gate_output_weight_norm=float(gate[3].weight.norm()),gate_output_bias=float(gate[3].bias))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--runs',nargs='+',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    manifest=json.loads(Path(args.manifest).read_text())
    device=torch.device('cuda')
    report=dict(manifest=args.manifest,manifest_sha256=sha(args.manifest),
                split=manifest['split'],starts=manifest['starts'],length=manifest['length'],
                precision='bf16 autocast; float32 norms/dot decomposition',models=[])
    for run in args.runs:
        root=Path(run);config=argparse.Namespace(**json.loads((root/'config.json').read_text()))
        config.compile=False
        torch.manual_seed(config.seed)
        instances=models(config,device)
        if len(instances)!=1:raise ValueError('Expected one model per run')
        name,model=next(iter(instances.items()));model.eval()
        torch.set_num_threads(1)
        data=open_bytes(config.data,manifest['split'])
        initial=measure(model,data,manifest['starts'],manifest['length'],device)
        model.load_state_dict(torch.load(root/'weights.pt',map_location=device,weights_only=True)[name])
        trained=measure(model,data,manifest['starts'],manifest['length'],device)
        row=dict(run=run,checkpoint_sha256=sha(root/'weights.pt'),config_sha256=sha(root/'config.json'),
                 initial=initial,trained=trained)
        report['models'].append(row);print(json.dumps(row),flush=True)
        del instances,model
    output.parent.mkdir(parents=True,exist_ok=True)
    report['source_sha256']={str(p):sha(p) for p in [Path(__file__),Path('model/emission.py')]}
    output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
