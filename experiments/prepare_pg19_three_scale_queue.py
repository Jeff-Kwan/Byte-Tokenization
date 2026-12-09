"""Prepare the staged single-seed PG19 screen; never launches training."""
import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

from experiments.prepare_pg19_fusion_queue import ROOT, prepare
from experiments.tools.config import load_config, normalize_config


def write(path,value):
    path.write_text(json.dumps(value,indent=2)+'\n')


def stage_one(output):
    base=vars(load_config(ROOT/'configs/pg19-hierarchy-3scale-256d.json'))
    runs=[]
    for letter,softplus,latent in (('A',False,False),('B',False,True),('C',True,False),('D',True,True)):
        config=dict(base,
            lambda_emit_levels=[0.,0.] if softplus else [.5,.5],
            lambda_gate_confidence_levels=[0.,0.] if softplus else [.5,.5],
            lambda_gate_softplus_levels=[.05,.05] if softplus else [0.,0.],
            latent_ntp='low_rank' if latent else 'none',
            latent_ntp_weights=[0.,1.] if latent else None,
            latent_ntp_bottlenecks=[w//2 for w in base['scale_widths'][1:]] if latent else None)
        config=vars(normalize_config(config))
        name=letter+'-'+('softplus' if softplus else 'probability')+('-latent' if latent else '')
        runs.append((name,config))
    manifest=prepare(output,runs)
    specification=json.loads(manifest.read_text())
    specification.update(study='three-scale-seven-run',stage=1,
        controls='Single seed5678; fresh initialization per arm; Stage2 defaults to lowest validation PPL with both native emission rates below40%.')
    write(manifest,specification)
    return manifest


def followup_study(output, study):
    """Portable inputs for the reported follow-ups; never read ignored runs/."""
    base = vars(load_config(ROOT/'configs/pg19-hierarchy-3scale-256d.json'))
    base.update(lambda_emit_levels=[0.,0.], lambda_gate_confidence_levels=[0.,0.],
                lambda_gate_softplus_levels=[.05,.005], gate_softplus_power=2.,
                latent_ntp='none', latent_ntp_weights=None, latent_ntp_bottlenecks=None)
    if study == 'upper-tenth':
        runs = [('softplus-upper-tenth', base)]
    else:
        baseline = vars(load_config(ROOT/'configs/pg19-baseline-256d-8.json'))
        def byte_model(depth):
            return dict(baseline, layers_per_scale=[[depth]], layer_widths=[base['width']]*depth,
                        layer_mixers=['swa']+['global-rope']*(depth-2)+['swa'],
                        lr=base['lr'], min_lr=base['min_lr'], lambda_latent_ntp=0.)
        if study == 'baselines':
            runs = [('baseline-6', byte_model(6)), ('baseline-8', byte_model(8))]
        elif study == 'middle-comparison':
            runs = [('baseline-6', byte_model(6))]
            for depths, decoders, mixer, latent in (
                    ([1,1,2], [1,1], 'global-rope', False),
                    ([1,1,2], [1,1], 'global-rope', True),
                    ([1,1,2], [1,1], 'swa', False),
                    ([1,1,2], [1,1], 'swa', True),
                    ([1,2,2], [2,1], 'global-rope', False),
                    ([1,2,2], [2,1], 'swa', False)):
                config = dict(base, layers_per_scale=[depths], decoder_depths=decoders,
                    post_fine_layers=decoders[0], scale_mixers=['swa',mixer,'global-rope'],
                    emission_ceilings=[.5,.8], latent_ntp='low_rank' if latent else 'none',
                    latent_ntp_weights=[0.,1.] if latent else None,
                    latent_ntp_bottlenecks=[w//2 for w in base['scale_widths'][1:]] if latent else None)
                name = '-'.join(map(str,depths))+'-middle-'+mixer+('-latent1' if latent else '')
                runs.append((name, config))
        else:
            raise ValueError(f'unknown study: {study}')
    manifest = prepare(output, [(name, vars(normalize_config(c))) for name,c in runs])
    spec = json.loads(manifest.read_text())
    spec.update(study=study, controls='Fresh seed5678; no weights resumed. Prepare only; explicit launch is separate.')
    write(manifest, spec)
    return manifest


def select_reference(stage1_manifest,spec):
    """Use completed deterministic validation only; never rank a partial queue."""
    completion=json.loads((stage1_manifest.parent/'complete.json').read_text())
    statuses={row['name']:row['status'] for row in completion['runs']}
    if set(statuses)!={row['name'] for row in spec['runs']} or any(value not in ('completed','failed') for value in statuses.values()):
        raise ValueError('stage1 must finish before automatic selection')
    candidates=[];records=[]
    for entry in spec['runs']:
        row=dict(reference=entry['name'].split('-')[0],status=statuses[entry['name']])
        records.append(row)
        if row['status']!='completed':continue
        path=Path(entry['output'])/'evaluation.json'
        report=json.loads(path.read_text())
        if report.get('split')!='validation' or report.get('emission_policy')!='threshold-0.5' or len(report['models'])!=1:
            raise ValueError('selection requires one deterministic validation result per run')
        result=next(iter(report['models'].values()))
        if len(result['gates'])!=2:raise ValueError('two native gate rates required')
        rates=[0. if gate['eligible']==0 and gate['emitted']==0 else gate['emission_frequency'] for gate in result['gates']]
        ppl=result['byte_perplexity']
        valid=math.isfinite(ppl) and ppl>0 and all(rate is not None and math.isfinite(rate) and 0<=rate<.4 for rate in rates)
        row.update(ppl=ppl,native_emission_rates=rates,qualifies=valid,
            evaluation=str(path.resolve()),evaluation_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        if valid:candidates.append((ppl,row['reference']))
    if not candidates:raise ValueError('no completed stage1 run has both native emission rates below40%; no fallback selected')
    return min(candidates)[1],dict(rule='lowest deterministic validation PPL; BOTH native gate emission rates strictly below0.4',runs=records)


def stage_two(output,stage1_manifest,reference=None):
    spec=json.loads(stage1_manifest.read_text())
    if spec.get('study')!='three-scale-seven-run' or spec.get('stage')!=1:
        raise ValueError('stage2 requires a stage1 three-scale study manifest')
    selection=dict(rule='explicit reference override')
    if reference is None:reference,selection=select_reference(stage1_manifest,spec)
    entry=next(row for row in spec['runs'] if row['name'].split('-')[0]==reference)
    path=Path(entry['config'])
    base=vars(load_config(path))
    source=Path(spec['source']).resolve()
    if not source.is_dir():raise FileNotFoundError(source)
    # Reuse the exact stage1 source; selecting a reference never loads its weights.
    output=output.resolve();output.mkdir(parents=True,exist_ok=False)
    configs=output/'configs';configs.mkdir();runs=[]
    for index,(letter,longer,half) in enumerate((('E',True,False),('F',False,True),('G',True,True)),1):
        config=dict(base,routing_decays=[.999,.9995 if longer else .999])
        if half:
            field=('lambda_emit_levels' if base['lambda_emit_levels'][1] else 'lambda_gate_softplus_levels')
            config[field]=[base[field][0],base[field][1]*.5]
        name=f'{letter}-from-{reference}'
        config['output']=str(output/f'{index:02d}-{name}')
        config=vars(normalize_config(config))
        target=configs/f'{index:02d}-{name}.json';write(target,config)
        runs.append(dict(name=name,config=str(target),output=config['output'],hierarchy=True))
    manifest=output/'manifest.json'
    write(manifest,dict(source=str(source),runs=runs,study=spec['study'],stage=2,
        selected_reference=reference,selection=selection,reference_config=str(path.resolve()),
        reference_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        stage1_manifest=str(stage1_manifest.resolve()),
        controls='Fresh seed5678 runs; selected stage1 run is the unchanged anchor, not rerun or resumed.'))
    provenance_path=stage1_manifest.parent/'source-manifest.json'
    provenance=json.loads(provenance_path.read_text())
    provenance.update(reused_from=str(stage1_manifest.resolve()),controls='Same frozen source and selected reference settings; E-G alter only upper discount and/or upper emission penalty.')
    write(output/'source-manifest.json',provenance)
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--stage1-manifest',type=Path)
    parser.add_argument('--reference',choices=list('ABCD'),help='optional explicit A-D override; otherwise select lowest eligible validation PPL')
    parser.add_argument('--study', choices=['stage1','upper-tenth','middle-comparison','baselines'], default='stage1',
                        help='reported study to prepare; never launches training')
    args=parser.parse_args()
    if args.reference and not args.stage1_manifest:
        parser.error('--reference requires --stage1-manifest')
    if args.stage1_manifest and args.study != 'stage1':
        parser.error('--study cannot be combined with --stage1-manifest')
    stage=2 if args.stage1_manifest else 1
    label='stage'+str(stage) if args.study=='stage1' else args.study
    output=args.output or ROOT/'runs/pg19-16k'/('three-scale-'+label+'-'+datetime.now(ZoneInfo('Asia/Hong_Kong')).strftime('%Y%m%d-%H%M%S'))
    manifest=(stage_two(output,args.stage1_manifest,args.reference) if stage==2 else
              stage_one(output) if args.study=='stage1' else followup_study(output,args.study))
    print('Prepared:',manifest)
    if stage==1 and args.study=='stage1':print('Stage2 can select automatically after stage1 finishes; nothing launched.')


if __name__=='__main__':main()
