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
