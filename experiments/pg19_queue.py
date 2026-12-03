"""Serial PG19 config queue with isolated workers and advisory hierarchy checks."""
import argparse
import json
from datetime import datetime,timezone
from pathlib import Path
import subprocess
import sys


def write(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def train_one(path):
    import torch
    from experiments.experiment import train,save_json
    from experiments.config import load_config
    c=load_config(path)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    report=train(c,Path(c.output),torch.device('cuda'))
    save_json(Path(c.output)/'evaluation.json',report)


def queue(manifest):
    specification=json.loads(manifest.read_text());status=manifest.parent/'status.json'
    records=[]
    for entry in specification['runs']:
        row=dict(entry,status='starting',started=datetime.now(timezone.utc).isoformat())
        records.append(row);write(status,records)
        output=Path(entry['output']);output.mkdir(parents=True,exist_ok=True)
        if entry['hierarchy'] and entry.get('preflight',True):
            row['status']='preflight';write(status,records)
            config=json.loads(Path(entry['config']).read_text())
            stress=config.get('emission_ceiling')
            stress=.6 if stress is None else stress
            with (output/'preflight-console.log').open('x') as log:
                check=subprocess.run([sys.executable,'-u','-m','experiments.hierarchy_readiness','preflight',
                    '--config',entry['config'],'--output',str(output/'preflight'),'--stress-rate',str(stress)],stdout=log,stderr=subprocess.STDOUT)
            report=output/'preflight/report.json'
            row['preflight']=json.loads(report.read_text()).get('status') if report.exists() else 'process_failed'
            if check.returncode:
                row.update(status='preflight_failed',returncode=check.returncode,finished=datetime.now(timezone.utc).isoformat())
                write(status,records);continue
            # warning_oom is advisory; the fresh training worker keeps exact B/G.
        row['status']='training';write(status,records)
        with (output/'console.log').open('x') as log:
            result=subprocess.run([sys.executable,'-u','-m','experiments.pg19_queue','train-one','--config',entry['config']],stdout=log,stderr=subprocess.STDOUT)
        row.update(status='completed' if result.returncode==0 else 'failed',returncode=result.returncode,finished=datetime.now(timezone.utc).isoformat())
        write(status,records)
    write(manifest.parent/'complete.json',dict(finished=datetime.now(timezone.utc).isoformat(),runs=records))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('queue').add_argument('--manifest',type=Path,required=True)
    sub.add_parser('train-one').add_argument('--config',type=Path,required=True)
    a=p.parse_args()
    if a.command=='queue':queue(a.manifest)
    else:train_one(a.config)


if __name__=='__main__':main()
