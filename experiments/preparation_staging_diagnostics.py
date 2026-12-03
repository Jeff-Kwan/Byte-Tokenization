"""Opt-in preparation cotangent/replay fences; install before capturing regions.

Diagnostic only: no import-time CUDA work and no change to graph capture bodies.
The generated backward is reproduced from the installed Torch 2.14 contract.
Use only in a dedicated diagnostic process, never attach to running training.
"""
from contextlib import contextmanager
import inspect
import json
import types
import time
import weakref
import torch


def metadata(tensor):
    if tensor is None:
        return None
    return dict(shape=list(tensor.shape), stride=list(tensor.stride()),
                dtype=str(tensor.dtype), offset=tensor.storage_offset(),
                pointer=tensor.data_ptr(), storage=tensor.untyped_storage().data_ptr(),
                storage_bytes=tensor.untyped_storage().nbytes(),
                contiguous=tensor.is_contiguous(), requires_grad=tensor.requires_grad)


def staged_backward(static_outputs, static_inputs, graph, emit, synchronize):
    """Same copies/aliases as Graphed.backward, with diagnostic boundaries."""
    def backward(ctx, *grads):
        emit('entry_sync_begin'); synchronize(); emit('entry_sync_end')
        if len(grads) != len(static_outputs):
            raise RuntimeError('cotangent count mismatch')
        for i, (destination, source) in enumerate(zip(static_outputs, grads)):
            emit('cotangent', index=i, source=metadata(source), destination=metadata(destination))
            if destination is not None:
                if source is None:
                    raise RuntimeError('expected autograd-materialized gradient')
                if destination.data_ptr() != source.data_ptr():
                    emit('copy_begin', index=i)
                    destination.copy_(source)
                    synchronize(); emit('copy_complete', index=i)
                else:
                    emit('copy_skipped_same_pointer', index=i)
        emit('staging_sync_begin'); synchronize(); emit('staging_sync_end')
        emit('replay_begin'); graph.replay()
        synchronize(); emit('replay_complete')
        return tuple(x.detach() if x is not None else None for x in static_inputs)
    return torch.autograd.function.once_differentiable(backward)


@contextmanager
def capture_stream_journal(path):
    """Record actual capture/replay streams and pre-native-release callbacks.

Callbacks identify Python lifecycle boundaries, not exact allocator frees.
No graph is retained by this logger. Install before any captures of interest.
"""
    cls = torch.cuda.CUDAGraph
    begin, end, replay = cls.capture_begin, cls.capture_end, cls.replay
    active = True
    with open(path, 'x', buffering=1) as log:
        def emit(event, **fields):
            if active:
                log.write(json.dumps(dict(time_ns=time.monotonic_ns(), event=event, **fields))+'\n')
                log.flush()
        def on_begin(graph, *args, **kwargs):
            stream = torch.cuda.current_stream()
            emit('capture_begin', graph=id(graph), stream=stream.cuda_stream)
            return begin(graph, *args, **kwargs)
        def on_end(graph, *args, **kwargs):
            result = end(graph, *args, **kwargs)
            identity = id(graph)
            emit('capture_end', graph=identity, pool=list(graph.pool()))
            graph.register_destroy_callback(lambda: emit('before_native_release', graph=identity))
            return result
        def on_replay(graph, *args, **kwargs):
            emit('replay', graph=id(graph), stream=torch.cuda.current_stream().cuda_stream)
            return replay(graph, *args, **kwargs)
        cls.capture_begin, cls.capture_end, cls.replay = on_begin, on_end, on_replay
        try:
            yield
        finally:
            cls.capture_begin, cls.capture_end, cls.replay = begin, end, replay
            active = False


@contextmanager
def preparation_staging_fences(path):
    from execution import capture
    original = capture.capture_autograd
    restorations = []
    with open(path, 'x', buffering=1) as log:
        def wrapped(module, *args, **kwargs):
            owner = original(module, *args, **kwargs)
            if type(module).__name__ != 'PreparationRegion':
                return owner
            pending = [owner.replay]; seen = set(); classes = []
            while pending:
                value = pending.pop()
                if id(value) in seen:
                    continue
                seen.add(id(value))
                if isinstance(value, types.FunctionType):
                    pending.extend(c.cell_contents for c in value.__closure__ or ())
                elif isinstance(value, type) and issubclass(value, torch.autograd.Function):
                    classes.append(value)
            if len(classes) != 1:
                raise RuntimeError('unsupported generated autograd closure')
            cls = classes[0]; old = cls.backward
            values = inspect.getclosurevars(inspect.unwrap(old)).nonlocals
            required = {'static_grad_outputs', 'static_grad_inputs', 'bwd_graph'}
            if not required <= values.keys():
                raise RuntimeError('installed Graphed.backward contract changed')
            identity = owner.identity
            def emit(event, **fields):
                log.write(json.dumps(dict(time_ns=time.monotonic_ns(),owner=identity,event=event,**fields))+'\n')
                log.flush()
            emit('bound_backward_graph', graph=id(values['bwd_graph']))
            restorations.append((weakref.ref(cls), weakref.ref(old)))
            cls.backward = staticmethod(staged_backward(values['static_grad_outputs'],
                values['static_grad_inputs'], values['bwd_graph'], emit, torch.cuda.synchronize))
            cls.backward._original_backward = old
            return owner
        capture.capture_autograd = wrapped
        try:
            yield
        finally:
            capture.capture_autograd = original
            for cls_ref, fn_ref in restorations:
                cls, fn = cls_ref(), fn_ref()
                if cls is not None and fn is not None:
                    cls.backward = staticmethod(fn)
