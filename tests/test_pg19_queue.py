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


def test_five_run_preparation_order_and_matched_protocol(tmp_path):
    from experiments.prepare_pg19_fusion_queue import prepare
    from experiments.tools.config import load_config
    manifest=prepare(tmp_path/'queue')
    spec=json.loads(manifest.read_text())
    assert [r['name'] for r in spec['runs']]==['baseline-2','baseline-4','film','co-modulation','flex']
    for i,entry in enumerate(spec['runs']):
        c=load_config(entry['config'])
        assert c.width==128 and c.batch_size==16 and c.length==16384 and c.epochs==1
        assert c.group_size==(1 if i<2 else 3)
        assert c.filter_all_nul_windows and c.checkpoint_every==1000 and c.log_every==200
        if i>=2:
            assert c.lambda_emit==.1 and c.lambda_gate_confidence==0 and c.emission_ceiling==.5
            assert c.post_fine_layers==1 and c.layers_per_scale==[[1,2]]
    assert not (tmp_path/'queue'/'status.json').exists()  # Preparation never starts workers.


def test_source_freeze_excludes_hidden_backups_and_non_training_tools(tmp_path,monkeypatch):
    import shutil
    from experiments import prepare_pg19_fusion_queue as freezer
    root=tmp_path/'repo';root.mkdir()
    shutil.copytree(freezer.ROOT/'configs',root/'configs')
    for name in ('model/current.py','model/.ipynb_checkpoints/retired.py',
                 'experiments/__pycache__/generated.py','profiling/tool.py','diagnostics/tool.py'):
        path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('# fixture\n')
    monkeypatch.setattr(freezer,'ROOT',root)
    monkeypatch.setattr(freezer.subprocess,'check_output',lambda *a,**k:'fixture-head\n')
    manifest=freezer.prepare(tmp_path/'queue')
    frozen=json.loads((manifest.parent/'source-manifest.json').read_text())
    assert set(frozen['files'])=={'model/current.py'}
