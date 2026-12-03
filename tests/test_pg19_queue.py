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
