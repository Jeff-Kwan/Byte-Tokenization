import json
import pytest
from experiments.tools.training_telemetry import TrainingTelemetry,compact_replay_stats,buffered_telemetry


def test_compact_replay_stats_report_only_real_fixed_regions():
    stats=dict(backend='native-variable',execution_protocol='selected-then-packed-rewards',
        upstream=dict(calls=5,hits=3,captures=1,shapes=1,extra='omit'),
        preparation=dict(calls=5,hits=3,captures=1),layout=dict(calls=5,hits=3),
        result=dict(calls=5,hits=1),native_calls=dict(selected=5,reward=5),
        capacities=dict(selected=[0,128,256],reward=[0,128,256]))
    before=json.dumps(stats);compact=compact_replay_stats(stats)
    assert compact['upstream']['captures']==1 and 'extra' not in compact['upstream']
    assert compact['preparation']['hits']==3
    assert not {'selected','reward','native_reasons','allocation'}&compact.keys()
    assert json.dumps(stats)==before


def test_actual_sampled_lengths_include_rejected_and_duplicate_routes(tmp_path):
    t=TrainingTelemetry(tmp_path/'events.jsonl',model_name='m')
    assert t.summary()['sampled_coarse_sequence_lengths']=={}
    t.begin(1,[dict(batch_row=i,source_byte_offset=i*10) for i in range(2)])
    t.observe(0,[[0,2,2],[8,8,10]],[[10]*3]*2,[[0,2,2],[0,0,0]],[False,True],.5)
    assert t.summary()['sampled_coarse_sequence_lengths'][0]==dict(count=6,min=0,mean=5.,median=5.,max=10)
    assert t.summary()['actual_coarse_token_volume']['reward_level0'] == 4
    # Repeated reports don't reset the cumulative distribution.
    assert t.summary()['sampled_coarse_sequence_lengths'][0]['count']==6
    t.begin(2,[dict(batch_row=0,source_byte_offset=20)])
    t.observe(0,[[3]],[[10]],[[3]],[False],.5)
    s=t.summary()['sampled_coarse_sequence_lengths'][0]
    assert s['count']==7 and s['median']==3 and s['mean']==pytest.approx(33/7)


def test_unique_skip_accounting_buffering_and_identity(tmp_path):
    p=tmp_path/'events.jsonl';t=TrainingTelemetry(p,model_name='m',book_offsets=[0,100,200])
    t.begin(4,[dict(batch_row=3,source_byte_offset=123),dict(batch_row=5,source_byte_offset=30)])
    t.observe(0,[[8,7,8],[2,2,2]],[[8]*3]*2,[[0,0,0],[2,2,2]],[True,False],.5)
    t.observe(1,[[8,8,8],[2,2,2]],[[8]*3]*2,[[0,0,0],[2,2,2]],[True,False],.5)
    assert not p.exists()
    summary=t.summary();assert summary['windows_examined']==2 and summary['windows_skipped']==1
    assert summary['batches_with_skip']==1 and summary['per_level_trigger_counts']=={0:1,1:1}
    assert summary['skip_percent']==50
    t.begin(4,[dict(batch_row=7,source_byte_offset=170)])
    t.observe(0,[[8]*3],[[8]*3],[[0,0,0]],[True],.5)
    assert t.summary()['batches_with_skip']==1
    t.flush();rows=[json.loads(x) for x in p.read_text().splitlines()]
    assert len(rows)==2 and rows[0]['first_triggering_level']==0
    assert rows[0]['book_index']==1 and rows[0]['source_byte_offset']==123 and rows[0]['batch_row']==3
    assert rows[0]['sampled_emission_counts']==[8,7,8]
    t.begin(5,[dict(batch_row=0,source_byte_offset=123)])
    t.observe(0,[[8]*3],[[8]*3],[[0,0,0]],[True],.5)
    assert t.summary()['windows_skipped']==3 and t.summary()['distinct_source_windows_skipped']==2


def test_truncation_telemetry_distinguishes_sampled_executed_and_skipped(tmp_path):
    t=TrainingTelemetry(tmp_path/'events.jsonl',model_name='m',ceiling_mode='truncate')
    t.begin(1,[dict(batch_row=i,source_byte_offset=i*10) for i in range(2)])
    t.observe(0,[[8,2],[4,7]],[[8,8],[8,8]],[[4,2],[4,4]],[False,False],.5)
    s=t.summary()
    assert s['windows_skipped']==s['batches_with_skip']==0
    assert s['windows_capped']==2 and s['emissions_removed']==7
    assert s['actual_coarse_token_volume']=={'selected_level0':8,'reward_level0':6}
    assert s['sampled_coarse_sequence_lengths'][0]['max']==8
    assert not t.path.exists()
    t.flush();events=[json.loads(line) for line in t.path.read_text().splitlines()]
    assert events[0]['action']=='truncate' and events[0]['executed_emission_counts']==[4,2]
    assert events[0]['sampled_emission_counts']==[8,2]
