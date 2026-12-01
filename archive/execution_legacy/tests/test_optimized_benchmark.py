import pytest
from experiments.benchmark_optimized_pg19 import window_average,parse_args,statistics_ms


def test_utilization_averages_only_measurement_window_and_weights_duration():
    samples=[dict(time=-1,gpu=100),dict(time=1,gpu=20),dict(time=3,gpu=80),dict(time=10,gpu=100)]
    assert window_average(samples,0,4)==50
    assert window_average(samples,0,1)==20
    assert window_average(samples,4,9) is None


def test_minimum_window_and_honest_control_defaults():
    with pytest.raises(SystemExit):parse_args(['--layout','baseline','--arm','control','--steps','499','--output','unused.json'])
    a=parse_args(['--layout','hierarchy','--arm','optimized','--output','unused.json'])
    assert a.steps==500 and a.warmup==320 and a.log_every==100
    assert a.logging_style=='light' and a.input_mode=='windows'
    b=parse_args(['--layout','baseline','--arm','control','--output','unused.json'])
    assert b.logging_style=='legacy' and b.log_every==10


def test_preflight_requires_nonzero_optimizer_update():
    with pytest.raises(SystemExit):parse_args(['--layout','hierarchy','--arm','optimized','--preflight-only','--output','unused.json'])
    args=parse_args(['--layout','hierarchy','--arm','optimized','--preflight-only','--lr','.001','--steps','6','--output','unused.json'])
    assert args.lr==.001


def test_stream_distribution_arithmetic_mean_and_p95():
    report=statistics_ms([1,2,3,10])
    assert report['mean_ms']==4 and report['median_ms']==2.5
    assert report['p95_ms']==pytest.approx(8.95)
