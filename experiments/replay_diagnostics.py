"""Opt-in host-only replay decision journal. Never retains tensors or owners."""
from contextlib import contextmanager
import json
import time
import weakref


@contextmanager
def synchronize_replay_backwards(path, *, snapshot=None, annotations=True):
    """Opt-in public autograd Node hooks around captured backward execution.

    Install before capture. Hooks attach to the returned graphed Function node,
    before OwnedReplay adds its lifetime edge; no generated closure is inspected
    or monkey-patched. Native host exceptions between hooks leave an unmatched
    begin record; outer training diagnostics retain the exception traceback.
    """
    import torch
    from pathlib import Path
    from execution import capture
    original = capture.capture_autograd
    stream = open(path, 'x', buffering=1)
    restorations = []  # Weak owner/function refs; never retain graph resources.
    handles = {}
    active = True
    annotation_api = None
    recorded_annotations = {}
    if annotations:
        from torch.cuda import graph_annotations
        available = graph_annotations.is_available()
        stream.write(json.dumps(dict(event='annotation_support', available=available))+'\n')
        if available:
            annotation_api = graph_annotations
    def wrapped(module, *args, **kwargs):
        if annotation_api is not None:
            kwargs['enable_annotations'] = True
        owner = original(module, *args, **kwargs)
        if annotation_api is not None:
            # The public API returns a live Mapping view whose entries disappear
            # on retirement. Preserve plain CPU metadata at capture completion.
            recorded_annotations.update(dict(annotation_api.get_kernel_annotations()))
        label, identity = type(module).__name__, owner.identity
        owner_ref = weakref.ref(owner)
        replay = owner.replay
        restorations.append((owner_ref, weakref.ref(replay)))
        def emit(event, **fields):
            stream.write(json.dumps(dict(time_ns=time.monotonic_ns(), region=label,
                owner=identity, event=event, **fields))+'\n')
        def instrumented(*values):
            outputs = replay(*values)
            if not active:
                return outputs
            values = (outputs,) if isinstance(outputs, torch.Tensor) else outputs
            nodes = {value.grad_fn for value in values if isinstance(value, torch.Tensor)
                     and value.requires_grad and value.grad_fn is not None}
            if len(nodes) > 1:
                raise RuntimeError('captured callable must expose one autograd node')
            for node in nodes:
                token = id(node)
                if token in handles:
                    continue
                def before(grads):
                    emit('begin')
                    try:
                        torch.cuda.synchronize()
                        emit('input_fence')
                        current = owner_ref()
                        if snapshot is not None and current is not None:
                            snapshot(label, current, grads)
                        del current
                    except BaseException as error:
                        emit('error', phase='before_node', error=repr(error))
                        raise
                def after(_grad_inputs, _grad_outputs):
                    try:
                        torch.cuda.synchronize()
                        emit('gpu_complete')
                    except BaseException as error:
                        emit('error', phase='node', error=repr(error))
                        raise
                pair = (node.register_prehook(before), node.register_hook(after))
                # Graphed backward is a public Python autograd Node and supports
                # weak refs. Drop handle metadata when that node dies.
                reference = weakref.ref(node, lambda _ref, token=token: handles.pop(token, None))
                handles[token] = (reference, pair)
            return outputs
        owner.replay = instrumented
        return owner
    capture.capture_autograd = wrapped
    try:
        yield
    finally:
        active = False
        capture.capture_autograd = original
        for _reference, pair in list(handles.values()):
            for handle in pair:
                handle.remove()
        handles.clear()
        for owner_ref, replay_ref in restorations:
            owner, replay = owner_ref(), replay_ref()
            if owner is not None and replay is not None:
                owner.replay = replay
        if annotation_api is not None:
            annotation_path = Path(str(path)+'.annotations.json')
            annotation_path.write_text(json.dumps(recorded_annotations, default=str)+'\n')
        stream.close()


@contextmanager
def trace_replay_decisions(path,step=lambda:0,*,enabled=True):
    if not enabled:
        yield
        return
    from execution.cache import ReplayCache
    from execution.residency import ResidencyManager
    stream=open(path,'x',buffering=65536)
    originals=[]
    def emit(event,**fields):
        stream.write(json.dumps(dict(step=step(),time_ns=time.monotonic_ns(),event=event,**fields),default=str)+'\n')
    def cache_info(cache,key):
        allocation=cache.allocations.get(key)
        entry=cache.entries.get(key)
        resources=cache.resources(entry) if entry is not None else None
        return dict(cache=getattr(cache,'residency_name','unregistered'),key=repr(key),
                    capacity=allocation.capacity if allocation else None,
                    owner_id=id(resources.owner) if resources and resources.owner is not None else None,
                    in_use=bool(getattr(resources.owner,'in_use',False)) if resources else False,
                    dependencies=[id(x) for x in resources.dependencies] if resources else [])
    def patch(cls,name,factory):
        original=getattr(cls,name);originals.append((cls,name,original))
        setattr(cls,name,factory(original))
    def decision(original):
        def call(cache,key,admit,**kwargs):
            result=original(cache,key,admit,**kwargs)
            emit('resolve',**cache_info(cache,key),admitted=bool(admit),serving=repr(result),
                 resident=result in cache.entries,approved=cache.approved is not None)
            return result
        return call
    def accessed(original):
        def call(cache,key):
            result=original(cache,key);emit('replay',**cache_info(cache,key));return result
        return call
    def captured(original):
        def call(cache):
            emit('capture_begin',cache=getattr(cache,'residency_name','unregistered'))
            stream.flush();return original(cache)
        return call
    def capture_finished(original):
        def call(cache,*args):
            elapsed=original(cache,*args)
            emit('capture_end',cache=getattr(cache,'residency_name','unregistered'),elapsed_ms=elapsed,
                 entries=[cache_info(cache,key) for key in cache.entries])
            stream.flush();return elapsed
        return call
    def manager_event(name):
        def factory(original):
            def call(manager,*args,**kwargs):
                # Metadata only. Resources and cache keys are converted to plain
                # strings/integers before I/O, never stored in journal closures.
                entries=[]
                if name in ('_quiesce','_release_closure'):
                    for registration in manager.registrations:
                        for key in registration.cache.entries:
                            entries.append(cache_info(registration.cache,key))
                victims=([dict(cache=getattr(cache,'residency_name','unregistered'),key=repr(key))
                          for cache,key in args[1]] if name=='_release_closure' else [])
                emit(name+'_begin',entries=entries,victims=victims,manager_clock=manager.clock)
                stream.flush()
                try:result=original(manager,*args,**kwargs)
                except BaseException as error:
                    emit(name+'_error',error=repr(error));stream.flush();raise
                emit(name+'_end',manager_clock=manager.clock)
                stream.flush();return result
            return call
        return factory
    patch(ReplayCache,'resolve',decision);patch(ReplayCache,'accessed',accessed)
    patch(ReplayCache,'captured',captured)
    patch(ReplayCache,'capture_finished',capture_finished)
    for name in ('_quiesce','_release_closure','end_step'):
        patch(ResidencyManager,name,manager_event(name))
    try:yield
    finally:
        for cls,name,original in reversed(originals):setattr(cls,name,original)
        stream.close()
