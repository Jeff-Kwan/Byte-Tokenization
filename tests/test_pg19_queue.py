import json
from types import SimpleNamespace
from experiments.pg19_queue import queue


def test_training_failure_continues_and_preflight_oom_is_advisory(tmp_path,monkeypatch):
    runs=[dict(name=str(i),output=str(tmp_path/str(i)),config=str(tmp_path/f'{i}.json'),hierarchy=i==1) for i in range(3)]
    for entry in runs:__import__('pathlib').Path(entry['config']).write_text(json.dumps({'emission_ceiling':.5}))
    manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps(dict(runs=runs)))
    calls=[]
    def run(command,**kwargs):
        calls.append(command)
        if 'preflight' in command:
            out=__import__('pathlib').Path(command[command.index('--output')+1]);out.mkdir()
            (out/'report.json').write_text(json.dumps(dict(status='warning_oom')))
            return SimpleNamespace(returncode=0)
        return SimpleNamespace(returncode=7 if command[-1]==runs[0]['config'] else 0)
    monkeypatch.setattr('experiments.pg19_queue.subprocess.run',run)
    queue(manifest)
    result=json.loads((tmp_path/'complete.json').read_text())['runs']
    assert [r['status'] for r in result]==['failed','completed','completed']
    assert result[1]['preflight']=='warning_oom'
    assert len(calls)==4
    preflight=next(c for c in calls if 'preflight' in c)
    assert preflight[preflight.index('--stress-rate')+1]=='0.5'
