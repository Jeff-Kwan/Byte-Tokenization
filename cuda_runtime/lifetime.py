"""Autograd-owned replay resources and completed-step eviction.

This module owns GPU resources; the pure scheduling policy stays CUDA-free.
"""
import gc
from itertools import count
import weakref
import torch

_IDENTITIES=count()


class _KeepReplayAlive(torch.autograd.Function):
    @staticmethod
    def forward(ctx, owner, *values):
        ctx.owner=owner
        owner.contexts.add(ctx)
        for producer in owner.producer_chain():producer.borrowers.add(ctx)
        ctx.save_for_backward(owner._sentinel)
        ctx.set_materialize_grads(False)
        outputs=tuple(value.view_as(value) for value in values)
        ctx.mark_non_differentiable(*(out for value,out in zip(values,outputs) if not value.requires_grad))
        return outputs

    @staticmethod
    def backward(ctx, *grads):
        return (None,*grads)


class OwnedReplay:
    """An autograd edge pins graphs AND attention buffers until its graph dies."""
    def __init__(self, replay, parameters=(), resources=(), *, input_contract=None):
        self.replay=replay;self.parameters=tuple(parameters)
        self.resources=tuple(resources);self.contexts=weakref.WeakSet();self.borrowers=weakref.WeakSet()
        self.identity=next(_IDENTITIES);self._sentinel=torch.empty(0);self.producers=()
        self.input_contract=input_contract

    @property
    def in_use(self):return bool(self.contexts or self.borrowers)

    def producer_chain(self):
        seen=set();pending=list(getattr(self,'producers',()))
        while pending:
            producer=pending.pop()
            if producer in seen:continue
            seen.add(producer);yield producer
            pending.extend(getattr(producer,'producers',()))

    def assert_reusable(self):
        # Saved tensors survive an unfinished or retain_graph backward. A normal
        # backward frees them even if the Python result is still reachable.
        for ctx in set(self.contexts)|set(self.borrowers):
            try:
                ctx.saved_tensors
            except RuntimeError:
                continue
            raise RuntimeError('replay buffer is still needed by unfinished or retained backward')

    def __call__(self,*inputs):
        if self.input_contract is not None:self.input_contract.check(inputs)
        self.assert_reusable()
        outputs=self.replay(*inputs,*self.parameters)
        single=isinstance(outputs,torch.Tensor)
        values=(outputs,) if single else outputs
        if torch.is_grad_enabled() and any(value.requires_grad for value in values):
            # Output edges run for parameter-only/input-only gradient queries too.
            # An input sentinel can remain unvisited after completed autograd.grad.
            values=_KeepReplayAlive.apply(self,*values)
            return values[0] if single else values
        return outputs


class BoundaryEviction:
    """One pending replacement; never delete from forward or accumulate retirees.

    The caller invokes finish only AFTER backward, optimizer, and releasing all
    step results. If a retained autograd graph is still reachable, admission
    waits. CUDA completion and cyclic collection happen only on eviction demand.
    """
    def __init__(self):self.pending=None;self.evictions=0;self.blocked=0
    def propose(self,request):self.pending=request
    def finish(self,graphs,demand,limit,owner=lambda entry:entry):
        request=self.pending
        if request is None:return False
        if limit<1:
            self.pending=None;return False
        if request in graphs or len(graphs)<limit or request not in demand.recent:
            self.pending=None;return False
        # All capture/replay streams must finish BEFORE Python cyclic collection.
        torch.cuda.synchronize();gc.collect()
        for victim in demand.eviction_order(graphs):
            entry=graphs[victim];replay=owner(entry)
            if getattr(replay,'in_use',False):continue
            del graphs[victim];demand.forget(victim)
            self.pending=None;self.evictions+=1
            del replay,entry
            # Reclaim graph/function closure cycles while the device is quiescent,
            # instead of leaving collection to a later capture or replay.
            gc.collect()
            torch.cuda.empty_cache()
            return True
        self.blocked+=1
        return False
