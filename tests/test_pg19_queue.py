import pytest
import json
from types import SimpleNamespace
from experiments.pg19_queue import queue


def test_head_dimension_is_validated_before_scale_width_arithmetic():
    from experiments.tools.config import normalize_config
    with pytest.raises(ValueError, match='head_dim must be positive'):
        normalize_config(dict(output='unused', layers_per_scale=[[1,1,1]],
                              width=8, head_dim=0, scale_widths=[8,8,8]))


def test_queue_only_trains_and_continues_after_failure(tmp_path,monkeypatch):
    runs=[dict(name=str(i),output=str(tmp_path/str(i)),config=str(tmp_path/f'{i}.json'),hierarchy=i==1,preflight=True) for i in range(3)]
    for entry in runs:__import__('pathlib').Path(entry['config']).write_text(json.dumps({'emission_ceiling':.5}))
    manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps(dict(runs=runs)))
    calls=[]
    def run(command,**kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=7 if command[-1]==runs[0]['config'] else 0)
    monkeypatch.setattr('experiments.pg19_queue.subprocess.run',run)
    queue(manifest)
    result=json.loads((tmp_path/'complete.json').read_text())['runs']
    assert [r['status'] for r in result]==['failed','completed','completed']
    assert len(calls)==3
    assert all('train-one' in command for command in calls)


def test_source_freeze_excludes_hidden_backups_and_non_training_tools(tmp_path,monkeypatch):
    import shutil
    from experiments import prepare_pg19_fusion_queue as freezer
    root=tmp_path/'repo';root.mkdir()
    shutil.copytree(freezer.ROOT/'configs',root/'configs')
    for name in ('model/current.py','model/.ipynb_checkpoints/retired.py',
                 'experiments/__pycache__/generated.py','diagnostics/tool.py'):
        path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('# fixture\n')
    monkeypatch.setattr(freezer,'ROOT',root)
    monkeypatch.setattr(freezer.subprocess,'check_output',lambda *a,**k:'fixture-head\n')
    manifest=freezer.prepare(tmp_path/'queue')
    frozen=json.loads((manifest.parent/'source-manifest.json').read_text())
    assert set(frozen['files'])=={'model/current.py'}


def test_queue_continues_after_setup_and_launch_failures(tmp_path,monkeypatch):
    runs=[dict(name=str(i),output=str(tmp_path/str(i)),config=str(i)) for i in range(3)]
    old=tmp_path/'0';old.mkdir();(old/'console.log').write_text('preserve this run')
    manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps(dict(runs=runs)))
    calls=[]
    def run(command,**kwargs):
        calls.append(command[-1])
        if command[-1]=='1':raise OSError('worker unavailable')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr('experiments.pg19_queue.subprocess.run',run)
    queue(manifest)
    result=json.loads((tmp_path/'complete.json').read_text())['runs']
    assert [r['status'] for r in result]==['failed','failed','completed']
    assert calls==['1','2'] and (old/'console.log').read_text()=='preserve this run'
    assert all(r['error'] for r in result[:2])


def test_training_defaults_and_presets_use_g2_without_dedup():
    from pathlib import Path
    from experiments.tools.config import build_parser, load_config
    config = build_parser().parse_args(['train', '--output', 'unused'])
    assert config.group_size == 2 and not hasattr(config, 'deduplicate_routes')
    for path in (Path(__file__).resolve().parents[1] / 'configs').glob('pg19*.json'):
        config = load_config(path)
        hierarchy = any(len(depths) > 1 for depths in config.layers_per_scale)
        assert config.group_size == (2 if hierarchy else 1), path
        assert not hasattr(config, 'deduplicate_routes'), path


def test_old_execution_fields_are_ignored_and_not_serialized():
    from experiments.tools.config import normalize_config
    old=dict(native_variable_regions=False,cuda_graph_backbone=True,
        cuda_graph_selected=True,cuda_graph_reward=True,coarse_bucket_size=1024,
        reward_graph_admission_hits=7,bucket_reward_rows=True,replay_costs='old.json',
        replay_horizon=100,coarse_graph_cache=4,reward_graph_cache=16,
        reward_graph_cache_gib=16.,detailed_replay_logging=True)
    config=normalize_config(dict(output='unused',layers_per_scale=[[1,2]],**old))
    assert not set(old)&vars(config).keys()
    assert config.group_size==2
    with __import__('pytest').raises(ValueError,match='unknown'):
        normalize_config(dict(output='unused',not_a_setting=True))


def test_next_study_queue_settings(tmp_path):
    from pathlib import Path
    from experiments.prepare_pg19_fusion_queue import NEXT_RUNS, prepare
    from experiments.tools.config import load_config
    manifest = prepare(tmp_path / 'queue', NEXT_RUNS)
    runs = json.loads(manifest.read_text())['runs']
    assert len(runs) == 8
    configs = [load_config(r['config']) for r in runs]
    for run, config in zip(runs, configs):
        assert config.batch_size == 16 and config.length == 16384
        assert config.epochs == 1 and not hasattr(config, 'deduplicate_routes')
        assert config.group_size == (2 if run['hierarchy'] else 1)
    assert configs[0].lambda_gate_confidence == .1
    assert all(c.lambda_gate_confidence == 0 for c in configs[1:])
    assert [c.scale_integration for c in configs[1:4]] == ['film', 'co-modulation', 'slot-flex']
    assert all(c.width == 128 and c.coarse_width == 256 for c in configs[1:4])
    assert configs[4].layer_widths == [128, 256, 256, 128]
    assert configs[5].width == 128 and configs[5].layers_per_scale == [[2]]
    assert configs[6].layer_widths == [256] * 8
    assert configs[6].layer_mixers == ['swa'] * 2 + ['global-rope'] * 4 + ['swa'] * 2
    assert configs[7].layers_per_scale == [[2, 4]] and configs[7].post_fine_layers == 2


def test_old_dedup_setting_is_discarded_not_reenabled():
    from experiments.tools.config import normalize_config
    config = normalize_config(dict(output='unused', deduplicate_routes=True))
    assert not hasattr(config, 'deduplicate_routes')


def test_three_scale_config_and_direct_constructor_reject_invalid_upper_settings():
    from experiments.tools.config import normalize_config
    from model.architecture.three_scale import ThreeScaleHierarchy
    base = dict(output='unused', layers_per_scale=[[1, 1, 2]], width=8, head_dim=4)
    config = normalize_config(dict(base, routing_decays=[.9, .99], decoder_depths=[0, 1],
        latent_ntp='low_rank', latent_ntp_weights=[.1, 1.], latent_ntp_bottlenecks=[4, 4]))
    assert config.routing_decays == [.9, .99] and config.decoder_depths == [0, 1]
    for update in (dict(routing_decays=[.9, 1.1]), dict(lambda_emit_levels=[0., -1.]),
                   dict(lambda_gate_softplus_levels=[0., float('nan')]),
                   dict(lambda_gate_confidence_levels=[0., -1.]),
                   dict(emission_ceilings=[.5, 0.]), dict(decoder_depths=[0, -1]),
                   dict(latent_ntp='low_rank', latent_ntp_weights=[0., -1.]),
                   dict(latent_ntp='low_rank', latent_ntp_bottlenecks=[4, 8])):
        with pytest.raises(ValueError):
            normalize_config(dict(base, **update))
        with pytest.raises(ValueError):
            ThreeScaleHierarchy((1, 1, 2), dim=8, heads=2, **update)
    with pytest.raises(ValueError, match='three-scale'):
        normalize_config(dict(base, layers_per_scale=[[1, 2]], routing_decays=[.9, .99]))


def test_stage2_selects_lowest_validation_ppl_below_both_native_caps(tmp_path):
    import json
    import pytest
    from experiments.prepare_pg19_three_scale_queue import select_reference
    runs=[]
    for letter,ppl,rates in [('A',2.1,[.4,.2]),('B',2.2,[.2,.41]),('C',2.8,[.2,.3]),('D',2.7,[.3,.39])]:
        output=tmp_path/letter;output.mkdir()
        report=dict(split='validation',emission_policy='threshold-0.5',models={'model':dict(byte_perplexity=ppl,
            gates=[dict(eligible=100,emitted=int(rate*100),emission_frequency=rate) for rate in rates])})
        (output/'evaluation.json').write_text(json.dumps(report))
        runs.append(dict(name=letter,output=str(output)))
    spec=dict(runs=runs);manifest=tmp_path/'manifest.json'
    (tmp_path/'complete.json').write_text(json.dumps(dict(runs=[dict(name=row['name'],status='completed') for row in runs])))
    chosen,evidence=select_reference(manifest,spec)
    assert chosen=='D' and [r['qualifies'] for r in evidence['runs']]==[False,False,True,True]
    for row in runs:
        path=tmp_path/row['name']/'evaluation.json';report=json.loads(path.read_text())
        report['models']['model']['gates'][1]['emission_frequency']=.4
        path.write_text(json.dumps(report))
    with pytest.raises(ValueError,match='no fallback'):select_reference(manifest,spec)
    (tmp_path/'complete.json').write_text(json.dumps(dict(runs=[dict(name='A',status='completed')])))
    with pytest.raises(ValueError,match='must finish'):select_reference(manifest,spec)


def test_portable_reported_studies_prepare_without_run_artifacts(tmp_path):
    from pathlib import Path
    from experiments.prepare_pg19_three_scale_queue import followup_study
    from experiments.tools.config import load_config
    for study,count in (('middle-comparison',7),('baselines',2),('upper-tenth',1)):
        manifest=followup_study(tmp_path/study,study)
        rows=json.loads(manifest.read_text())['runs']
        assert len(rows)==count
        configs=[load_config(row['config']) for row in rows]
        for c in configs:
            assert (c.width,c.head_dim,c.batch_size,c.length,c.seed)==(256,64,16,16384,5678)
            assert c.lr==3e-4 and c.min_lr==3e-5 and c.epochs==1
        assert not (manifest.parent/'status.json').exists()
        assert (manifest.parent/'source/experiments/pg19-source.json').is_file()
        if study=='middle-comparison':
            assert configs[0].layer_mixers==['swa']+['global-rope']*4+['swa']
            assert [c.scale_mixers[1] for c in configs[1:]]==['global-rope']*2+['swa']*2+['global-rope','swa']
            assert [c.latent_ntp for c in configs[1:]]==['none','low_rank','none','low_rank','none','none']
            for c in configs[1:]:
                assert c.group_size==2 and c.emission_ceilings==[.5,.8]
                assert c.lambda_gate_softplus_levels==[.05,.005] and c.routing_decays==[.999,.999]
                assert c.lambda_emit_levels==c.lambda_gate_confidence_levels==[0.,0.]
                if c.latent_ntp=='low_rank':
                    assert c.latent_ntp_weights==[0.,1.] and c.latent_ntp_bottlenecks==[128,128]
            assert configs[-1].layers_per_scale==[[1,2,2]] and configs[-1].decoder_depths==[2,1]
        elif study=='upper-tenth':assert configs[0].emission_ceilings==[.5,.5]
        else:assert configs[1].layer_mixers==['swa']+['global-rope']*6+['swa']
    # Tracked presets must remain portable before normalization resolves paths.
    root=Path(__file__).resolve().parents[1]
    for path in (root/'configs').glob('*.json'):
        values=json.loads(path.read_text())
        assert not Path(values['data']).is_absolute(),path
        assert not Path(values['output']).is_absolute(),path
