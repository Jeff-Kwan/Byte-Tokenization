import pytest
from profiling.metrics import window_average,statistics_ms


def test_utilization_uses_measurement_window_and_duration():
    samples=[dict(time=-1,gpu=100),dict(time=1,gpu=20),dict(time=3,gpu=80),dict(time=10,gpu=100)]
    assert window_average(samples,0,4)==50
    assert window_average(samples,0,1)==20
    assert window_average(samples,4,9) is None


def test_stream_statistics():
    report=statistics_ms([1,2,3,10])
    assert report['mean_ms']==4 and report['median_ms']==2.5
    assert report['p95_ms']==pytest.approx(8.95)


def test_component_memory_counts_transient_peak_without_summing_nested_ranges():
    from profiling.training import component_report
    class Event:
        def elapsed_time(self, other):return 2.
    def scope(key, name):
        return dict(key=key,name=name,before=(100,200),after=(100,200),start=Event(),end=Event())
    def allocation(ts, size, live, device=0):
        return dict(name='[memory]',ts=ts,args={'Device Type':1,'Device Id':device,
                    'Bytes':size,'Total Allocated':live,'Total Reserved':300})
    trace=dict(traceEvents=[
        dict(name='training_component/0/forward',cat='user_annotation',ph='X',ts=0,dur=10),
        dict(name='training_component/1/pool',cat='user_annotation',ph='X',ts=2,dur=4),
        dict(name='training_component/1/pool',cat='gpu_user_annotation',ph='X',ts=50,dur=1),
        allocation(3,80,180),allocation(4,-80,100),
        allocation(5,1000,1100,device=1)])
    rows=component_report(trace,[scope('training_component/0/forward','forward'),
                                 scope('training_component/1/pool','pool')],2,0)
    for row in rows.values():
        assert row['peak_live_allocated_bytes']==180
        assert row['peak_reserved_bytes']==300
        assert row['allocated_bytes_per_step']==40
        assert row['freed_bytes_per_step']==40
        assert row['net_allocated_bytes_per_step']==0
        assert row['stream_ms_per_step']==1
        assert row['stream_ms_per_call']==2


def test_shared_profiler_is_inactive_outside_diagnostic_pass():
    from profiling.training import TrainingProfiler
    meter=TrainingProfiler('cuda')  # Must not initialize CUDA.
    state=[]
    wrapped=meter.wrap(lambda value:state.append(value),'forward')
    with meter.region('step'):wrapped(3)
    assert state==[3] and meter._records is None
    with pytest.raises(ValueError):meter.measure(lambda:None,steps=0)
    with pytest.raises(ValueError):meter.measure(lambda:None,trace_path='unused.json')


"""Profiling instrumentation must not shadow mutable runtime counters."""
from profiling.metrics import CallProxy


def test_call_proxy_preserves_runtime_counter_updates():
    class Region:
        bucket_evictions = 0
        calls = 0

        def __call__(self, increment=1):
            self.calls += increment
            return self.calls

        def step_boundary(self):
            self.bucket_evictions += 1

    target = Region()
    trace = []

    def instrumented(*args, **kwargs):
        trace.append('call')
        return target(*args, **kwargs)

    proxy = CallProxy(target, instrumented)
    proxy.bucket_evictions += 3  # Runtime assigns through its selected region.
    assert target.bucket_evictions == 3
    target.bucket_evictions += 2  # Cache callbacks update the actual owner.
    assert proxy.bucket_evictions == 5
    proxy.step_boundary()
    assert target.bucket_evictions == proxy.bucket_evictions == 6
    assert proxy(increment=2) == target.calls == 2
    assert trace == ['call']
    assert set(vars(proxy)) == {'_value', '_call'}


@pytest.mark.parametrize('module_name',['profiling.profile_global_middle','diagnostics.stress_training'])
def test_driver_rejects_multiple_models_before_building(module_name,tmp_path,monkeypatch):
    import importlib
    from types import SimpleNamespace
    driver=importlib.import_module(module_name)
    config=SimpleNamespace(layers_per_scale=[[2],[4]],emission_ceiling=.5)
    monkeypatch.setattr(driver,'load_config',lambda path:config)
    def unexpected(*args,**kwargs):raise AssertionError('must reject before model construction')
    monkeypatch.setattr(driver,'models',unexpected)
    args=['driver']+(['baseline'] if 'profiling' in module_name else [])
    monkeypatch.setattr('sys.argv',args+['--config','unused','--output',str(tmp_path/'out')])
    with pytest.raises(ValueError,match='exactly one model'):
        driver.main()
