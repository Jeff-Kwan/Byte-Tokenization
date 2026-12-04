import json
import pytest
from experiments.tools.training_telemetry import TrainingTelemetry,compact_replay_stats,buffered_telemetry


@pytest.mark.parametrize('shared', [False, True])
def test_compact_native_reasons_aggregate_contexts_without_double_counting(shared):
    rows = [dict(reason='missing_compatible_graph', calls=5, role='ntp'),
            dict(reason='cost_based_bypass', calls=3, role='ntp'),
            dict(reason='missing_compatible_graph', calls=2, role='reward'),
            dict(reason='cost_based_bypass', calls=4, role='reward'),
            dict(reason='disabled', calls=1, role='reward')]
    allocation = dict(native_reasons=[{k:v for k,v in row.items() if k != 'role'} for row in rows])
    if shared:
        allocation.update(role_calls=dict(ntp=8, reward=7), role_native=dict(ntp=8, reward=7),
                          role_native_reasons=rows)
    stats = dict(allocation=allocation, selected={'captures': 2, 'shapes': 1}, reward=None)
    before = json.dumps(stats)
    compact = compact_replay_stats(stats)
    assert compact['selected'] == stats['selected'] and compact['reward'] is None
    assert compact['native_reasons'] == dict(missing_compatible_graph=7, cost_based_bypass=7, disabled=1)
    if shared:
        assert compact['role_native_reasons'] == dict(
            ntp=dict(missing_compatible_graph=5, cost_based_bypass=3),
            reward=dict(missing_compatible_graph=2, cost_based_bypass=4, disabled=1))
    else:
        assert 'role_native_reasons' not in compact
    assert json.dumps(stats) == before
    assert compact_replay_stats({})['native_reasons'] == dict(missing_compatible_graph=0, cost_based_bypass=0)


def test_actual_sampled_lengths_include_rejected_and_duplicate_routes(tmp_path):
    t=TrainingTelemetry(tmp_path/'events.jsonl',model_name='m')
    assert t.summary()['sampled_coarse_sequence_lengths']=={}
    t.begin(1,[dict(batch_row=i,source_byte_offset=i*10) for i in range(2)])
    t.observe(0,[[0,2,2],[8,8,10]],[[10]*3]*2,[[0,1,2],[0,1,2]],[False,True],.5)
    assert t.summary()['sampled_coarse_sequence_lengths'][0]==dict(count=6,min=0,mean=5.,median=5.,max=10)
    assert t.summary()['actual_coarse_token_volume']['reward_level0'] == 4
    # Repeated reports don't reset the cumulative distribution.
    assert t.summary()['sampled_coarse_sequence_lengths'][0]['count']==6
    t.begin(2,[dict(batch_row=0,source_byte_offset=20)])
    t.observe(0,[[3]],[[10]],[[0]],[False],.5)
    s=t.summary()['sampled_coarse_sequence_lengths'][0]
    assert s['count']==7 and s['median']==3 and s['mean']==pytest.approx(33/7)


def test_unique_skip_accounting_buffering_and_identity(tmp_path):
    p=tmp_path/'events.jsonl';t=TrainingTelemetry(p,model_name='m',book_offsets=[0,100,200])
    t.begin(4,[dict(batch_row=3,source_byte_offset=123),dict(batch_row=5,source_byte_offset=30)])
    t.observe(0,[[8,7,8],[2,2,2]],[[8]*3]*2,[[0,1,2],[0,1,2]],[True,False],.5)
    t.observe(1,[[8,8,8],[2,2,2]],[[8]*3]*2,[[0,1,2],[0,1,2]],[True,False],.5)
    assert not p.exists()
    summary=t.summary();assert summary['windows_examined']==2 and summary['windows_skipped']==1
    assert summary['batches_with_skip']==1 and summary['per_level_trigger_counts']=={0:1,1:1}
    assert summary['skip_percent']==50
    t.begin(4,[dict(batch_row=7,source_byte_offset=170)])
    t.observe(0,[[8]*3],[[8]*3],[[0,1,2]],[True],.5)
    assert t.summary()['batches_with_skip']==1
    t.flush();rows=[json.loads(x) for x in p.read_text().splitlines()]
    assert len(rows)==2 and rows[0]['first_triggering_level']==0
    assert rows[0]['book_index']==1 and rows[0]['source_byte_offset']==123 and rows[0]['batch_row']==3
    assert rows[0]['sampled_emission_counts']==[8,7,8]
    t.begin(5,[dict(batch_row=0,source_byte_offset=123)])
    t.observe(0,[[8]*3],[[8]*3],[[0,1,2]],[True],.5)
    assert t.summary()['windows_skipped']==3 and t.summary()['distinct_source_windows_skipped']==2
