import json
from types import SimpleNamespace
from experiments.pg19_queue import queue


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


def test_training_replay_has_no_implicit_or_saved_cache_quota(monkeypatch):
    from experiments.tools.config import normalize_config
    from model.runtime.execution import TrainingExecution
    from model.runtime import backbone_graph
    config = normalize_config(dict(output='unused', coarse_graph_cache=4,
        reward_graph_cache=16, reward_graph_cache_gib=16.,
        layers_per_scale=[[1, 2]], cuda_graph_backbone=True,
        cuda_graph_selected=True, cuda_graph_reward=True, optimize_routes=True))
    for field in ('coarse_graph_cache', 'reward_graph_cache', 'reward_graph_cache_gib'):
        assert not hasattr(config, field)
    captured = {}
    def adapter(model, *args, **kwargs):
        captured.update(kwargs)
        assert not args
        return object()
    monkeypatch.setattr(backbone_graph, 'AttentionBackboneGraphs', adapter)
    TrainingExecution(object(), None, config)
    assert not {'max_shapes', 'reward_cache', 'reward_cache_gib'} & captured.keys()


def test_next_study_queue_settings(tmp_path):
    from pathlib import Path
    from experiments.prepare_pg19_fusion_queue import NEXT_RUNS, prepare
    from experiments.tools.config import load_config
    costs = tmp_path / 'costs'
    manifest = prepare(tmp_path / 'queue', NEXT_RUNS, replay_costs_dir=costs)
    runs = json.loads(manifest.read_text())['runs']
    assert len(runs) == 8
    configs = [load_config(r['config']) for r in runs]
    for run, config in zip(runs, configs):
        assert config.batch_size == 16 and config.length == 16384
        assert config.epochs == 1 and not hasattr(config, 'deduplicate_routes')
        assert config.group_size == (2 if run['hierarchy'] else 1)
        if run['hierarchy']:
            assert config.replay_costs == str(costs / (run['name'] + '.json'))
    assert configs[0].lambda_gate_confidence == .1
    assert all(c.lambda_gate_confidence == 0 for c in configs[1:])
    assert [c.scale_integration for c in configs[1:4]] == ['film', 'co-modulation', 'slot-flex']
    assert all(c.width == 128 and c.coarse_width == 256 for c in configs[1:4])
    assert configs[4].layer_widths == [128, 256, 256, 128]
    assert configs[5].width == 128 and configs[5].layers_per_scale == [[2]]
    assert configs[6].layer_widths == [256] * 8
    assert configs[6].layer_mixers == ['swa'] * 2 + ['global-rope'] * 4 + ['swa'] * 2
    assert configs[7].layers_per_scale == [[2, 4]] and configs[7].post_fine_layers == 2
    assert not costs.exists()  # Preparation never runs calibration.


def test_old_dedup_setting_is_discarded_not_reenabled():
    from experiments.tools.config import normalize_config
    config = normalize_config(dict(output='unused', deduplicate_routes=True))
    assert not hasattr(config, 'deduplicate_routes')
