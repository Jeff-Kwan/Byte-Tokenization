"""Freeze one production Flex config and optionally launch asynchronous diagnostics."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[2]


def prepare(config,output,*,synchronous=False):
    output=output.resolve();output.mkdir(parents=True,exist_ok=False)
    c=json.loads(config.read_text())
    if c['scale_integration']!='slot-flex':raise ValueError('expected Flex fusion config')
    source=output/'source';hashes={}
    for folder in ('execution','model','experiments','scripts'):
        for path in (ROOT/folder).rglob('*.py'):
            relative=path.relative_to(ROOT);dest=source/relative
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
            hashes[str(relative)]=hashlib.sha256(dest.read_bytes()).hexdigest()
    c['output']=str(output/'training')
    config_path=output/'training-config.json';config_path.write_text(json.dumps(c,indent=2)+'\n')
    (output/'source-manifest.json').write_text(json.dumps(dict(files=hashes,
        controls='Original config and seed; fresh initialization; '+('per-region synchronization' if synchronous else 'asynchronous diagnostics')+'; no preflight. '
                 'Optimizer/RNG plus weights atomically checkpointed every1000, latest two retained.'),indent=2)+'\n')
    return config_path,source


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'configs/pg19-128d-fusion-flex.json')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--after-queue',type=Path,help='refuse launch while any entry in this status file remains active')
    p.add_argument('--launch',action='store_true')
    p.add_argument('--synchronize-regions',action='store_true',help='fence encoder/layout/pooling/selected/reward/result/backward/optimizer/retirement')
    p.add_argument('--sync-replay-backward',action='store_true',help='also fence each captured backward node; implies --synchronize-regions')
    a=p.parse_args()
    if a.sync_replay_backward:a.synchronize_regions=True
    if a.launch and a.after_queue:
        entries=json.loads(a.after_queue.read_text())
        if not entries or any(x.get('status') not in ('completed','failed') for x in entries):
            raise RuntimeError('protected queue has not completed training and validation')
    config,source=prepare(a.config,a.output,synchronous=a.synchronize_regions)
    if not a.launch:
        print(config);return
    session='pg19-flex-diagnostic-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')
    command=['env','PYTHONSAFEPATH=1','PYTHONPATH='+str(source),'CUDA_LAUNCH_BLOCKING=0',
        str(ROOT/'.venv/bin/python'),'-u','-m','experiments.train_with_diagnostics','--config',str(config),
        '--trace-window-lengths','--trace-replay','--recovery-history']
    if a.synchronize_regions:command.append('--synchronize-regions')
    if a.sync_replay_backward:command.append('--sync-replay-backward')
    shell=shlex.join(command)+' > '+shlex.quote(str(config.parent/'console.log'))+' 2>&1'
    subprocess.run(['tmux','new-session','-d','-s',session,'-c',str(ROOT),shell],check=True)
    (config.parent/'launch.json').write_text(json.dumps(dict(session=session,command=command),indent=2)+'\n')
    print('Launched',session,flush=True)


if __name__=='__main__':main()
