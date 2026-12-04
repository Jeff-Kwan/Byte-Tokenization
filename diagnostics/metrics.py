"""Shared measurement-only timing and GPU-utilization helpers."""
import statistics
import numpy as np
from cuda_runtime.utilization import NvmlSampler, window_average


class CallProxy:
    """Instrument calls while forwarding region state reads AND writes."""

    def __init__(self, value, call):
        object.__setattr__(self, '_value', value)
        object.__setattr__(self, '_call', call)

    def __getattr__(self, name):
        return getattr(self._value, name)

    def __setattr__(self, name, value):
        setattr(self._value, name, value)

    def __call__(self, *args, **kwargs):
        return self._call(*args, **kwargs)


def statistics_ms(values):
    return dict(mean_ms=statistics.mean(values),median_ms=statistics.median(values),
                p95_ms=float(np.quantile(values,.95)),min_ms=min(values),max_ms=max(values))
