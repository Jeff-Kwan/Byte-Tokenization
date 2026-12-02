import json
import pytest
from experiments.training_telemetry import TrainingTelemetry,compact_replay_stats,buffered_telemetry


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
    from model.attention_hierarchy import AttentionHierarchy
    from tests.test_multiscale_preparation import cpu_attention
    torch.set_num_threads(1);torch.manual_seed(12)
    m=cpu_attention(AttentionHierarchy((1,1),dim=8,heads=2,window=4,lambda_emit=.1,emit_penalty_power=2,
        count_standardized_advantage=False,lambda_count_advantage=0,efficiency_normalization='mean',emission_ceiling=.5))
    m.single_route_ntp=split;m.optimize_routes=m.deduplicate_routes=True;ref=copy.deepcopy(m)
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


@pytest.mark.parametrize("split,dedup",[(True,True),(True,False),(False,True),(False,False)])
def test_multiscale_event_first_level_and_second_level(tmp_path,split,dedup):
    import torch
    from experiments.experiment import models
    from tests.test_multiscale_preparation import configuration,cpu_attention
    torch.set_num_threads(1)
    for upper in (False,True):
        c=configuration();c.emission_ceiling=.5;c.lambda_emit=.1;c.emit_penalty_power=2;c.single_route_ntp=split;c.deduplicate_routes=dedup
        m=cpu_attention(next(iter(models(c,'cpu').values())));t=TrainingTelemetry(tmp_path/f'{upper}.jsonl',model_name='m',levels=2);m.training_observer=t
        t.begin(1,[dict(batch_row=i,source_byte_offset=i*10) for i in range(2)])
        a=torch.zeros(2,3,8,dtype=torch.bool);a[:,:,::2]=True;b=torch.zeros_like(a);b[:,:,::4]=True
        if upper:b[1]=a[1]
        else:a[1]=True
        m(torch.randint(256,(2,8)),3,actions=(a,b))['loss'].backward()
        assert t.summary()['windows_examined']==2 and t.summary()['windows_skipped']==1
        assert t.pending[0]['first_triggering_level']==int(upper)
        assert t.summary()['actual_coarse_token_volume']['selected_level0']==4
