import json
import pytest
from experiments.tools.training_telemetry import TrainingTelemetry,compact_replay_stats,buffered_telemetry


def test_unique_skip_accounting_buffering_and_identity(tmp_path):
    p=tmp_path/'events.jsonl';t=TrainingTelemetry(p,model_name='m',book_offsets=[0,100,200])
    t.begin(4,[dict(batch_row=3,source_byte_offset=123),dict(batch_row=5,source_byte_offset=30)])
    t.observe(0,[[8,7,8],[2,2,2]],[[8]*3]*2,[[0]*3,[0,1,2]],[True,False],.5)
    t.observe(1,[[8,8,8],[2,2,2]],[[8]*3]*2,[[0]*3,[0,1,2]],[True,False],.5)
    assert not p.exists()
    summary=t.summary();assert summary['windows_examined']==2 and summary['windows_skipped']==1
    assert summary['batches_with_skip']==1 and summary['per_level_trigger_counts']=={0:1,1:1}
    assert summary['skip_percent']==50
    t.begin(4,[dict(batch_row=7,source_byte_offset=170)])
    t.observe(0,[[8]*3],[[8]*3],[[0]*3],[True],.5)
    assert t.summary()['batches_with_skip']==1
    t.flush();rows=[json.loads(x) for x in p.read_text().splitlines()]
    assert len(rows)==2 and rows[0]['first_triggering_level']==0
    assert rows[0]['book_index']==1 and rows[0]['source_byte_offset']==123 and rows[0]['batch_row']==3
    assert rows[0]['sampled_emission_counts']==[8,7,8]
    t.begin(5,[dict(batch_row=0,source_byte_offset=123)])
    t.observe(0,[[8]*3],[[8]*3],[[0]*3],[True],.5)
    assert t.summary()['windows_skipped']==3 and t.summary()['distinct_source_windows_skipped']==2


def test_flush_on_error_and_compact_stats(tmp_path):
    t=TrainingTelemetry(tmp_path/'e.jsonl',model_name='m')
    try:
        with buffered_telemetry({'m':t}):
            t.begin(1,[dict(batch_row=0,source_byte_offset=0)])
            t.observe(0,[[7]],[[8]],[[0]],[True],.5)
            raise RuntimeError('failure')
    except RuntimeError:pass
    assert t.path.exists()
    assert compact_replay_stats({'selected':{'hits':3,'huge_tensor_pointer_history':['drop']}})['selected']=={'hits':3}


@pytest.mark.parametrize("split",[False,True])
def test_metadata_hook_preserves_math_rng_and_records_volume(tmp_path,split):
    import copy,torch
    from model.architecture.attention_hierarchy import AttentionHierarchy
    from tests.attention_reference import cpu_attention
    torch.set_num_threads(1);torch.manual_seed(12)
    m=cpu_attention(AttentionHierarchy((1,1),dim=8,heads=2,window=4,lambda_emit=.1,emission_ceiling=.5))
    m.optimize_routes=m.deduplicate_routes=True;ref=copy.deepcopy(m)
    t=TrainingTelemetry(tmp_path/'e.jsonl',model_name='m');m.training_observer=t
    t.begin(1,[dict(batch_row=i,source_byte_offset=20*i) for i in range(2)])
    x=torch.randint(256,(2,8));a=torch.zeros(2,3,8,dtype=torch.bool);a[0,:,::2]=True;a[1]=True
    state=torch.get_rng_state();out=m(x,3,actions=(a,));assert torch.equal(state,torch.get_rng_state())
    expected=ref(x,3,actions=(a,));out['loss'].backward();expected['loss'].backward()
    torch.testing.assert_close(out['loss'],expected['loss'])
    for p,q in zip(m.parameters(),ref.parameters()):
        assert (p.grad is None)==(q.grad is None)
        if p.grad is not None:torch.testing.assert_close(p.grad,q.grad)
    assert out['prediction_windows']==1
    assert t.summary()['windows_examined']==2 and t.summary()['windows_skipped']==1
    assert t.summary()['actual_coarse_token_volume']=={'selected_level0':4,'reward_level0':0}




@pytest.mark.slow
def test_runtime_identity_fields_and_workspace_env_decoding(monkeypatch, tmp_path):
    from cuda_runtime import runtime_identity as identity
    monkeypatch.setattr(identity, '_cache', None)
    cases = ((None, 'unset', False), ('0', '0', False), ('1', '1', True),
             ('true', 'true', True), ('false', 'false', False), ('yes', 'invalid:yes', False))
    for raw, state, enabled in cases:
        if raw is None:monkeypatch.delenv('TORCH_CUBLAS_WORKSPACE_CACHE', raising=False)
        else:monkeypatch.setenv('TORCH_CUBLAS_WORKSPACE_CACHE', raw)
        setting = identity.workspace_cache_setting()
        assert setting['state'] == state and setting['caching_enabled'] is enabled
        assert setting['new_explicit_workspace_path'] is (not enabled)
    monkeypatch.delenv('TORCH_CUBLAS_WORKSPACE_CACHE', raising=False)
    record = identity.runtime_identity(include_gpu=False, include_inductor=False, refresh=True)
    for field in ('created_utc', 'host', 'python', 'python_executable', 'torch',
                  'torch_git_version', 'torch_cuda', 'cudnn_version', 'triton_version',
                  'env', 'cublas_workspace', 'backends', 'gpu', 'git'):
        assert field in record, field
    assert record['gpu'] == dict(available=False)
    assert record['cublas_workspace']['state'] == 'unset'
    assert record['git']['head']
    assert isinstance(record['env']['TORCH_CUBLAS_WORKSPACE_CACHE'], type(None))
    json.dumps(record)  # JSON-safe
    directory = tmp_path / 'run'
    identity.write_runtime_identity(directory, include_gpu=False, include_inductor=False)
    saved = json.loads((directory / 'runtime.json').read_text())
    assert saved['torch'] == record['torch']
    assert saved['cublas_workspace']['state'] == 'unset'


@pytest.mark.slow
def test_capture_lifetime_journal_records_stream_ids_and_restores(tmp_path):
    import cuda_runtime.capture as capture
    from torch.cuda import CUDAGraph
    original = CUDAGraph.capture_begin
    assert capture._JOURNAL is None and CUDAGraph.capture_begin is original
    path = tmp_path / 'capture-lifetime.jsonl'
    with capture.capture_lifetime_journal(path) as journal:
        assert capture._JOURNAL is journal
        assert CUDAGraph.capture_begin is not original  # opt-in hook installed
        journal.record('synthetic_capture', stream=123456789, helper='forward')
        journal.helper('helper_capture_begin', 'forward', warmup_stream=987654321)
        with pytest.raises(RuntimeError):
            with capture.capture_lifetime_journal(tmp_path / 'second.jsonl'):
                pass
    assert capture._JOURNAL is None
    assert CUDAGraph.capture_begin is original  # fully restored
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    events = {row['event'] for row in rows}
    assert {'journal_start', 'journal_end', 'synthetic_capture',
            'helper_capture_begin'} <= events
    synthetic = [row for row in rows if row['event'] == 'synthetic_capture'][0]
    assert synthetic['stream'] == 123456789
    helper = [row for row in rows if row['event'] == 'helper_capture_begin'][0]
    assert helper['warmup_stream'] == 987654321 and helper['caller']
    assert rows[0]['workspace']['new_explicit_workspace_path'] in (True, False)
