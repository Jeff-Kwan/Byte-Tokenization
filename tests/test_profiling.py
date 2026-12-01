import pytest
from experiments.profiling import window_average,statistics_ms


def test_utilization_uses_measurement_window_and_duration():
    samples=[dict(time=-1,gpu=100),dict(time=1,gpu=20),dict(time=3,gpu=80),dict(time=10,gpu=100)]
    assert window_average(samples,0,4)==50
    assert window_average(samples,0,1)==20
    assert window_average(samples,4,9) is None


def test_stream_statistics():
    report=statistics_ms([1,2,3,10])
    assert report['mean_ms']==4 and report['median_ms']==2.5
    assert report['p95_ms']==pytest.approx(8.95)
