"""Exact-signature bookkeeping for fixed-region CUDA replay.

Adapters own capture, buffer contracts and safe completion before clearing.
Entries live until explicit clear; this cache does no allocation or eviction.
"""
from collections import deque
import time


class ReplayCache:
    def __init__(self, *, admission_hits=4, entries=None):
        if not 1 <= admission_hits <= 32:
            raise ValueError('admission hits must be in [1,32]')
        self.entries = {} if entries is None else entries
        self.admission_hits = admission_hits
        self._recent = deque(maxlen=32)
        self._clock = 0
        self._last_capture = -64
        self.requests = self.captures = self.replays = self.hits = 0
        self.capture_ms = 0.

    def observe(self, key):
        self.requests += 1
        self._clock += 1
        self._recent.append(key)
        return (self._clock - self._last_capture >= 64
                and self._recent.count(key) >= self.admission_hits)

    def captured(self):
        self._last_capture = self._clock
        self.captures += 1
        return time.perf_counter()

    def capture_finished(self, started):
        elapsed = (time.perf_counter() - started) * 1000
        self.capture_ms += elapsed
        return elapsed

    def accessed(self, key, *, hit=True):
        if key not in self.entries:
            raise KeyError(key)
        self.replays += 1
        self.hits += int(hit)

    def stats(self):
        return dict(calls=self.requests, hits=self.hits, replays=self.replays,
                    captures=self.captures, capture_ms=self.capture_ms,
                    shapes=len(self.entries))

    def reset(self):
        """Clear only after the adapter's safe completion/ownership checks.

        Lifetime counters remain cumulative. Live autograd contexts retain their
        owners after removal; forward-only outputs require completed consumption.
        """
        self.entries.clear()
        self._recent.clear()
        self._clock = 0
        self._last_capture = -64
