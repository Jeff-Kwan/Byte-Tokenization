"""Scoped capture-lifetime instrumentation; only enabled by a direct caller."""
import functools
import json
import os
import sys
import threading
import time
import weakref
from contextlib import contextmanager
from pathlib import Path
import torch
import cuda_runtime.capture as capture


def _native_stream(stream=None):
    try:
        return int((stream if stream is not None else torch.cuda.current_stream()).cuda_stream)
    except Exception:
        return None


def _caller(depth):
    try:
        frame = sys._getframe(depth)
        return f"{frame.f_code.co_filename.rsplit('/', 1)[-1]}:{frame.f_lineno}"
    except Exception:
        return None


class CaptureLifetimeJournal:
    """Opt-in JSONL journal of capture stream ids and CUDA graph lifetime events.

    Hooks the Python ``CUDAGraph.capture_begin/replay/reset`` methods plus the
    project capture helpers, recording native ``cuda_stream`` ids, graph ids,
    mempool ids where available and the cuBLAS workspace mode in effect. Graph
    owners are tracked only through weak references, so the journal never keeps a
    retired graph alive (matching the existing diagnostics' weak restoration).
    """

    stream = staticmethod(_native_stream)

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._file = self.path.open('a', buffering=1)
        self._original = {}
        self._refs = {}
        self._install()

    def _install(self):
        graph_class = torch.cuda.CUDAGraph
        for name in ('capture_begin', 'capture_end', 'replay', 'reset'):
            original = getattr(graph_class, name)
            self._original[name] = original
            setattr(graph_class, name, self._wrap(name, original))

    def _wrap(self, name, original):
        def wrapped(graph, *args, **kwargs):
            if capture._JOURNAL is not self:
                return original(graph, *args, **kwargs)
            graph_id = id(graph)
            self._track(graph, graph_id)
            stream = _native_stream()
            result = original(graph, *args, **kwargs)
            if name == 'capture_begin':
                self.record('capture_begin', graph=graph_id, stream=stream)
            elif name == 'capture_end':
                self.record('capture_end', graph=graph_id, stream=stream,
                            pool=self.pool_of(graph))
            elif name == 'replay':
                self.record('replay', graph=graph_id, stream=stream,
                            pool=self.pool_of(graph))
            else:
                self.record('reset', graph=graph_id, stream=stream,
                            pool=self.pool_of(graph))
            return result
        try:
            functools.update_wrapper(wrapped, original)
        except Exception:
            pass
        return wrapped

    def _track(self, graph, graph_id):
        if graph_id in self._refs:
            return
        try:
            def destroyed(_reference, graph_id=graph_id):
                if capture._JOURNAL is self:
                    self.record('destroy', graph=graph_id)
            self._refs[graph_id] = weakref.ref(graph, destroyed)
        except TypeError:
            self._refs[graph_id] = None

    def pool_of(self, graph):
        try:
            pool = graph.pool()
            return [int(value) for value in pool] if isinstance(pool, tuple) else str(pool)
        except Exception:
            return None

    def record(self, event, **fields):
        row = dict(event=event, time_ns=time.monotonic_ns(), **fields)
        try:
            with self._lock:
                self._file.write(json.dumps(row, default=str) + '\n')
        except Exception:
            pass

    def helper(self, event, helper, **fields):
        """High-level event from a capture helper; attribution via the caller frame."""
        self.record(event, helper=helper, caller=_caller(3), **fields)

    def close(self):
        self.record('journal_end')
        for name, original in self._original.items():
            setattr(torch.cuda.CUDAGraph, name, original)
        self._original.clear()
        self._refs.clear()
        try:
            self._file.close()
        except Exception:
            pass


@contextmanager
def capture_lifetime_journal(path):
    """Enable the opt-in capture/graph lifetime journal for this scope."""
    if capture._JOURNAL is not None:
        raise RuntimeError('capture lifetime journal already active')
    journal = CaptureLifetimeJournal(path)
    capture._JOURNAL = journal
    try:
        from experiments.tools.provenance import workspace_cache_setting
        journal.record('journal_start', workspace=workspace_cache_setting(),
                       current_stream=_native_stream(), pid=os.getpid(),
                       torch=torch.__version__,
                       capture_end_split=hasattr(torch.cuda.CUDAGraph, 'capture_end_pre'))
        yield journal
    finally:
        capture._JOURNAL = None
        journal.close()


