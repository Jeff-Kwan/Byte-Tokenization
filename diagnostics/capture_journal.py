"""Scoped native CUDA graph lifecycle logging; enabled only by a direct caller."""
import json
import os
import sys
import threading
import time
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import torch
from torch.cuda import graphs
import cuda_runtime.capture as capture


def _native_stream(stream=None):
    try:
        return int((stream if stream is not None else torch.cuda.current_stream()).cuda_stream)
    except Exception:
        return None


class CaptureLifetimeJournal:
    """Record native capture, instantiate, enqueue and destruction notifications.

    Replay-end means the asynchronous launch was attempted/enqueued, never GPU
    completion. Native destroy hooks also fire on reset; their annotation ID set
    may be empty when kernel annotations are disabled. Hooks retain this journal
    only while installed, and never retain graph objects or replay owners.
    """
    stream = staticmethod(_native_stream)

    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open('a', buffering=1)
        self._lock = threading.Lock()
        self._handles = [register(partial(self.graph_event, event)) for event, register in (
            ('capture_begin', graphs.register_graph_capture_start_hook),
            ('capture_end', graphs.register_graph_capture_end_hook),
            ('instantiate', graphs.register_graph_instantiate_hook),
            ('replay_start', graphs.register_graph_replay_start_hook),
            ('replay_end', graphs.register_graph_replay_end_hook))]
        self._handles.append(graphs.register_graph_destroy_hook(self.destroyed))

    def graph_event(self, event, graph):
        self.record(event, graph=id(graph), stream=_native_stream(),
                    **({} if event == 'capture_begin' else dict(pool=self.pool_of(graph))))

    def destroyed(self, graph_ids):
        self.record('destroy', graph_ids=sorted(graph_ids))

    @staticmethod
    def pool_of(graph):
        try:
            pool = graph.pool()
            return [int(value) for value in pool] if isinstance(pool, tuple) else str(pool)
        except Exception:
            return None

    def record(self, event, **fields):
        try:
            with self._lock:
                self._file.write(json.dumps(dict(event=event, time_ns=time.monotonic_ns(), **fields), default=str)+'\n')
        except Exception:
            pass

    def helper(self, event, helper, **fields):
        frame = sys._getframe(1)
        self.record(event, helper=helper,
            caller=f"{frame.f_code.co_filename.rsplit('/',1)[-1]}:{frame.f_lineno}", **fields)

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.record('journal_end')
        self._file.close()


@contextmanager
def capture_lifetime_journal(path):
    """Install removable native hooks and restore the diagnostic scope on exit."""
    if capture._JOURNAL is not None:
        raise RuntimeError('capture lifetime journal already active')
    journal = CaptureLifetimeJournal(path)
    capture._JOURNAL = journal
    try:
        from experiments.tools.provenance import workspace_cache_setting
        journal.record('journal_start', workspace=workspace_cache_setting(),
                       current_stream=_native_stream(), pid=os.getpid(), torch=torch.__version__,
                       replay_end='host enqueue notification; not GPU completion')
        yield journal
    finally:
        capture._JOURNAL = None
        journal.close()
