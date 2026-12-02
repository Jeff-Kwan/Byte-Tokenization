"""Profiling instrumentation must not shadow mutable runtime counters."""
from experiments.profiling import CallProxy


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
