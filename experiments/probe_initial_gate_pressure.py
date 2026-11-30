"""Shared-init routing-gradient pressure on mean emission for each gate family."""
import argparse,copy,json
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
from experiments.experiment import models,open_bytes,book_windows,windows,autocast
from model.emission import make_emission_gate
from model.routed import routing_loss

KINDS=['mlp','linear','mlp-softnorm','mlp-centered-softnorm','mlp-centered']


def dot(a,b):
    return sum(float((x.detach().double()*y.detach().double()).sum()) for x,y in zip(a,b))


def gradient(loss,parameters):
    values=torch.autograd.grad(loss,parameters,allow_unused=True)
    return tuple(torch.zeros_like(p) if g is None else g for p,g in zip(parameters,values))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--batches',type=int,default=3)
    args=parser.parse_args();output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    c=argparse.Namespace(**json.loads(Path(args.config).read_text()))
    c.emission_gate='mlp';c.single_route_ntp=False;c.deduplicate_routes=False;c.optimize_routes=False;c.compile=True
    torch.manual_seed(c.seed);reference=models(c,torch.device('cuda'))['2-2'].train();torch.set_num_threads(1)
    shared_gate=copy.deepcopy(reference.gates[0].state_dict())
    data=open_bytes(c.data,'train');candidates=list(book_windows(c.data,'train',len(data),c.length,drop_tails=True))
    rng=np.random.default_rng(c.seed+100)
    report=dict(config=args.config,batch=c.batch_size,length=c.length,group=c.group_size,split='train',
                controls='Shared backbone/pooling/fusion/readout initialization, common fine states, rewards and actions. Nonlinear gates also share RMSNorm/fc1 parameters. Zero output weights and identical biases.',
                note='Positive rate-direction means RL gradient descent increases mean emission. Each hypothetical AdamW update uses fresh state, LR.001; no fitting or retained update. FP32 head diagnostics and BF16 gradient direction control use common BF16 reward predictions.',rows=[],batches=[])
    for bi in range(args.batches):
        starts=rng.choice(candidates,c.batch_size,replace=False).tolist()
        tokens=windows(data,starts,c.length,torch.device('cuda'))
        gen=torch.Generator(device='cuda').manual_seed(c.seed+200+bi)
        with torch.no_grad(),autocast(torch.device('cuda')):
            fine=reference.stages[0](reference.embedding(tokens))[:,None]
            p=reference.gates[0](fine).squeeze(-1).float().sigmoid()
            actions=torch.rand((c.batch_size,c.group_size,c.length),device='cuda',generator=gen)<p
            result=reference(tokens,c.group_size,actions=(actions,));costs=result['byte_costs'].detach()
        del result
        report['batches'].append(dict(starts=starts,sampling_seed=c.seed+200+bi,initial_probability=float(p.mean())))
        for kind in KINDS:
            gate=make_emission_gate(c.width,kind,c.init_emit_prob,weight_limit=4.).cuda()
            if kind!='linear':gate.load_state_dict(shared_gate)
            saved=copy.deepcopy(gate.state_dict());params=tuple(gate.parameters())
            for precision in ['fp32','bf16']:
                context=lambda:autocast(torch.device('cuda')) if precision=='bf16' else nullcontext()
                def forward_loss(modulated):
                    with context():z=gate(fine).squeeze(-1).float()
                    return routing_loss(costs,z.expand_as(actions),actions,routing_decay=c.routing_decay,
                        count_standardized_advantage=modulated,efficiency_temperature=c.efficiency_temperature,
                        efficiency_normalization=c.efficiency_normalization)
                def probability():
                    with context():z=gate(fine).squeeze(-1).float()
                    return z.sigmoid().mean()
                gate.load_state_dict(saved)
                gp=gradient(probability(),params)
                pred_loss=forward_loss(False);pred_value=float(pred_loss.detach());pred=gradient(pred_loss,params)
                mod_loss=forward_loss(True);mod_value=float(mod_loss.detach());mod=gradient(mod_loss,params)
                correction=tuple(a-b for a,b in zip(mod,pred))
                for component,g in [('predictive',pred),('efficiency_correction',correction),('modulated',mod)]:
                    row=dict(batch=bi,gate=kind,precision=precision,component=component,
                        rate_direction_per_unit_sgd_lr=-dot(gp,g),bias_loss_gradient=float(g[-1].detach()),
                        output_weight_gradient_norm=float(g[-2].detach().norm()),loss=mod_value if component=='modulated' else pred_value if component=='predictive' else mod_value-pred_value)
                    gate.load_state_dict(saved)
                    before=float(probability().detach())
                    with torch.no_grad():
                        for parameter,grad in zip(params,g):parameter.add_(grad,alpha=-.001)
                    row['sgd_change_percentage_points']=(float(probability().detach())-before)*100
                    gate.load_state_dict(saved)
                    opt=torch.optim.AdamW(params,lr=.001)
                    before=float(probability().detach())
                    for parameter,grad in zip(params,g):parameter.grad=grad.detach().clone()
                    opt.step()
                    after=float(probability().detach())
                    row.update(adamw_emission_before=before,adamw_emission_after=after,adamw_change_percentage_points=(after-before)*100)
                    gate.load_state_dict(saved);opt.zero_grad(set_to_none=True)
                    report['rows'].append(row);print(json.dumps(row),flush=True)
            del gate
        del fine,tokens,costs,actions,p
        output.parent.mkdir(parents=True,exist_ok=True)
        output.with_suffix('.progress.json').write_text(json.dumps(report,indent=2)+'\n')
    output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
