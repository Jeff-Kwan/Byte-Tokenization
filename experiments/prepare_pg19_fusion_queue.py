"""Prepare PG19 model queues and frozen source; launch only with --launch."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[1]
RUNS=(('baseline-2','pg19-baseline-128d-2swa.json'),
      ('baseline-4','pg19-baseline-128d.json'),
      ('film','pg19-128d-fusion-film.json'),
      ('co-modulation','pg19-128d-fusion-co-modulation.json'),
      ('flex','pg19-128d-fusion-flex.json'))


WIDE_RUNS=(
    ('256d-baseline-2', 'pg19-comparison-256d-baseline-2.json'),
    ('256d-baseline-4', 'pg19-comparison-256d-baseline-4.json'),
    ('256d-film', 'pg19-comparison-256d-film.json'),
    ('256d-bilinear', 'pg19-comparison-256d-bilinear.json'),
    ('256d-flex', 'pg19-comparison-256d-flex.json'),
    ('128-256-128-baseline-2', 'pg19-comparison-128-256-128-baseline-2.json'),
    ('128-256-128-baseline-4', 'pg19-comparison-128-256-128-baseline-4.json'),
    ('128-256-128-film', 'pg19-comparison-128-256-128-film.json'),
    ('128-256-128-bilinear', 'pg19-comparison-128-256-128-bilinear.json'),
    ('128-256-128-flex', 'pg19-comparison-128-256-128-flex.json'),
)

NEXT_RUNS=(
    ('256d-bilinear-confidence', 'pg19-256d-bilinear-confidence.json'),
    ('128-256-128-film', 'pg19-comparison-128-256-128-film.json'),
    ('128-256-128-bilinear', 'pg19-comparison-128-256-128-bilinear.json'),
    ('128-256-128-flex', 'pg19-comparison-128-256-128-flex.json'),
    ('128-256-128-baseline-4', 'pg19-comparison-128-256-128-baseline-4.json'),
    ('128d-baseline-2', 'pg19-baseline-128d-2swa.json'),
    ('256d-baseline-8', 'pg19-baseline-256d-8.json'),
    ('256d-bilinear-2-4-post2', 'pg19-256d-bilinear-2-4-post2.json'),
)

def prepare(output, runs=None, *, replay_costs_dir=None):
    output=output.resolve();output.mkdir(parents=True,exist_ok=False)
    source=output/'source';source.mkdir();hashes={}
    for directory in ('cuda_runtime','model','experiments','diagnostics'):
        for path in (ROOT/directory).rglob('*.py'):
            if directory == 'diagnostics' and path.relative_to(ROOT/directory).as_posix() not in ('__init__.py', 'replay_costs.py', 'setup.py'):
                continue
            if any(part.startswith('.') or part == '__pycache__' for part in path.relative_to(ROOT).parts):
                continue
            relative=path.relative_to(ROOT);dest=source/relative
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
            hashes[str(relative)]=hashlib.sha256(dest.read_bytes()).hexdigest()
    configs=output/'configs';configs.mkdir();entries=[]
    for index,(name,preset) in enumerate(RUNS if runs is None else runs,1):
        c=json.loads((ROOT/'configs'/preset).read_text())
        c['filter_all_nul_windows']=True
        c['output']=str(output/f'{index:02d}-{name}')
        if replay_costs_dir is not None and len(c['layers_per_scale'][0])>1:
            c['replay_costs']=str(replay_costs_dir.resolve()/f'{name}.json')
        config=configs/f'{index:02d}-{name}.json';config.write_text(json.dumps(c,indent=2)+'\n')
        entries.append(dict(name=name,config=str(config),output=c['output'],hierarchy=len(c['layers_per_scale'][0])>1))
    manifest=output/'manifest.json'
    manifest.write_text(json.dumps(dict(source=str(source),runs=entries),indent=2)+'\n')
    (output/'source-manifest.json').write_text(json.dumps(dict(
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        files=hashes,controls='Fresh random initialization; B16/T16384; hierarchy G2, baseline G1; one epoch; corrected bias/norm decay; NUL filter; ceiling0.5; asynchronous lightweight logging.'),indent=2)+'\n')
    return manifest


def launch(manifest):
    manifest=manifest.resolve();spec=json.loads(manifest.read_text());source=Path(spec['source'])
    session='pg19-'+manifest.parent.name[-40:]
    command=['env','PYTHONSAFEPATH=1','PYTHONPATH='+str(source),'CUDA_LAUNCH_BLOCKING=0',
             'TORCHINDUCTOR_CACHE_DIR='+str(ROOT/'cache/torchinductor'),
             'TRITON_CACHE_DIR='+str(ROOT/'cache/triton'),
             'BYTE_REPLAY_COST_CACHE='+str(ROOT/'cache/replay-costs'),
             str(ROOT/'.venv/bin/python'),'-u','-m','experiments.pg19_queue','queue','--manifest',str(manifest)]
    shell=shlex.join(command)+' > '+shlex.quote(str(manifest.parent/'queue-console.log'))+' 2>&1'
    subprocess.run(['tmux','new-session','-d','-s',session,'-c',str(ROOT),shell],check=True)
    print('Launched tmux:',session)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path)
    p.add_argument('--manifest',type=Path,help='use an already prepared frozen queue')
    selection=p.add_mutually_exclusive_group()
    selection.add_argument('--wide',action='store_true',help='prepare the ten 256D/128-256-128 baseline and fusion runs')
    selection.add_argument('--next-study',action='store_true',help='prepare the eight G2 confidence, expansion and depth-comparison runs')
    p.add_argument('--replay-costs-dir',type=Path,help='artifact directory; hierarchy files are named RUN-NAME.json; training resolves missing costs automatically')
    p.add_argument('--launch',action='store_true',help='explicitly start serial training in tmux')
    args=p.parse_args()
    if args.manifest and args.output:p.error('choose --manifest or --output')
    manifest=args.manifest or prepare(args.output or ROOT/'runs/pg19-16k'/('comparison128-queue-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')), NEXT_RUNS if args.next_study else WIDE_RUNS if args.wide else None, replay_costs_dir=args.replay_costs_dir)
    print('Prepared manifest:',manifest.resolve())
    if args.launch:launch(manifest)


if __name__=='__main__':main()
