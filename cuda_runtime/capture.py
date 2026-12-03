"""Model-independent differentiable CUDA capture with private cotangent staging.

Also hosts the opt-in capture/graph-lifetime journal used by the diagnostic training
path. The journal is disabled by default; capture helpers only pay one global None
check on the hot path, and no synchronization or CUDA allocation is added when off.
"""
import functools
import json
import os
import sys
import threading
import time
import weakref
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
import types

_JOURNAL = None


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
            if _JOURNAL is not self:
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
                if _JOURNAL is self:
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
        global _JOURNAL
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
    global _JOURNAL
    if _JOURNAL is not None:
        raise RuntimeError('capture lifetime journal already active')
    journal = CaptureLifetimeJournal(path)
    _JOURNAL = journal
    try:
        from cuda_runtime.runtime_identity import workspace_cache_setting
        journal.record('journal_start', workspace=workspace_cache_setting(),
                       current_stream=_native_stream(), pid=os.getpid(),
                       torch=torch.__version__,
                       capture_end_split=hasattr(torch.cuda.CUDAGraph, 'capture_end_pre'))
        yield journal
    finally:
        _JOURNAL = None
        journal.close()


def capture_forward(function,static,*,dtype=None,warmup=3):
    """Shared forward-only capture; adapters supply already-owned input buffers."""
    from cuda_runtime.backend_lifetime import install_backend_lifetime_guards
    install_backend_lifetime_guards()
    device=static[0].device;stream=torch.cuda.Stream(device=device)
    current=torch.cuda.current_stream(device);stream.wait_stream(current)
    journal=_JOURNAL
    if journal is not None:
        journal.helper('helper_capture_begin','forward',warmup_stream=_native_stream(stream),
                       current_stream=_native_stream(current))
    def autocast():return nullcontext() if dtype is None else torch.autocast('cuda',dtype=dtype,cache_enabled=False)
    with torch.cuda.stream(stream),torch.no_grad(),autocast():
        for _ in range(warmup):function(*static)
    current.wait_stream(stream);torch.cuda.synchronize();torch.cuda.empty_cache()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph),torch.no_grad(),autocast():output=function(*static)
    if journal is not None:
        journal.helper('helper_capture_end','forward',graph=id(graph),
                       warmup_stream=_native_stream(stream),pool=journal.pool_of(graph))
    return graph,output


def replay_tensors(replay,parameters=()):
    """Inventory tensors held by a callable's capture/autograd closures.

    PyTorch's graph backward cotangents can live outside its private pools.
    Traverse function closures and autograd methods, never modules/globals or
    tensor grad_fn graphs. Existing references only; no copies or new buffers.
    """
    excluded={(p.device,p.untyped_storage().data_ptr()) for p in parameters}
    pending=[replay];seen=set();tensors={}
    while pending:
        value=pending.pop()
        if id(value) in seen:continue
        seen.add(id(value))
        if isinstance(value,torch.Tensor):
            key=(value.device,value.untyped_storage().data_ptr())
            if key not in excluded:tensors[key]=value
        elif isinstance(value,(tuple,list)):pending.extend(value)
        elif isinstance(value,dict):pending.extend(value.values())
        elif isinstance(value,types.FunctionType):
            pending.extend(cell.cell_contents for cell in (value.__closure__ or ()))
        elif isinstance(value,type) and issubclass(value,torch.autograd.Function):
            pending.extend(getattr(value,name) for name in ('forward','backward'))
    return tuple(tensors.values())


def capture_autograd(module, inputs, borrowed=None, resources=(),*,dtype=torch.bfloat16, enable_annotations=False):
    """Capture independent surfaces, or read-only producer-owned inputs.

    Borrowing requires cache keys tied to storage identity and producer lifetime
    references. Only the adapters supplying persistent replay outputs use it;
    eager tensors retain independent staging. Backward cotangents stay private.
    """
    from cuda_runtime.backend_lifetime import install_backend_lifetime_guards
    install_backend_lifetime_guards()
    borrowed=borrowed or {}
    journal=_JOURNAL
    if journal is not None:
        journal.helper('helper_capture_begin','autograd',current_stream=_native_stream(),
                       dtype=str(dtype))
    named = tuple(module.named_parameters())
    names = tuple(name for name, _ in named)
    parameters = tuple(parameter for _, parameter in named)
    leaves = tuple(p.detach().requires_grad_(p.requires_grad) for p in parameters)
    samples = tuple((x.detach() if i in borrowed else torch.zeros_like(x)).requires_grad_(x.requires_grad)
                    for i,x in enumerate(inputs))
    annotation = nullcontext
    if enable_annotations:
        from torch.cuda import graph_annotations
        if not graph_annotations.is_available():
            raise RuntimeError('CUDA graph kernel annotations requested but unavailable')
        annotation = lambda: graph_annotations.mark_kernels(type(module).__name__)
    def forward(*values):
        args, weights = values[:len(inputs)], values[len(inputs):]
        with annotation():
            return torch.func.functional_call(module, dict(zip(names, weights)), args)
    with (nullcontext() if dtype is None else torch.autocast('cuda', dtype=dtype, cache_enabled=False)):
        replay = torch.cuda.make_graphed_callables(forward, (*samples, *leaves),
                    num_warmup_iters=2, allow_unused_input=True,
                    **({'enable_annotations': True} if enable_annotations else {}))
    if journal is not None:
        journal.helper('helper_capture_end','autograd',current_stream=_native_stream(),
                       replay=type(replay).__name__)
    from cuda_runtime.lifetime import OwnedReplay
    from cuda_runtime.staging import BorrowedInputs
    contract=BorrowedInputs.capture(inputs,borrowed) if borrowed else None
    owned=OwnedReplay(replay,parameters,resources,input_contract=contract)
    owned.module=module
    owned.static_inputs=samples
    owned.static_tensors=replay_tensors(replay,parameters)
    owned.producers=tuple(binding.owner for binding in borrowed.values())
    return owned
