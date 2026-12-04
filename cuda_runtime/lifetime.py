"""Autograd-owned replay resources.

This module owns GPU resources; the pure scheduling policy stays CUDA-free.
"""
from itertools import count
from contextlib import contextmanager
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
        self.pool_lease=None

    @property
    def in_use(self):
        return bool(self.contexts or self.borrowers or
                    self.pool_lease is not None and self.pool_lease.owner_pinned(self))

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
        if self.pool_lease is not None:self.pool_lease.check_member(self)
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


class _PoolBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, lease, *values):
        ctx.lease = lease
        lease.contexts.add(ctx)
        ctx.save_for_backward(lease.sentinel)
        ctx.set_materialize_grads(False)
        outputs = tuple(value.view_as(value) for value in values)
        ctx.mark_non_differentiable(*(out for value, out in zip(values, outputs) if not value.requires_grad))
        return outputs

    @staticmethod
    def backward(ctx, *grads):
        return (None, *grads)


class PoolLease:
    def __init__(self, device=None):
        self.device = device
        self.members = weakref.WeakSet()
        self.contexts = weakref.WeakSet()
        self.sentinel = torch.empty(0)
        self._pool = self._capture_stream = self._event = self._stream = None
        self._ntp = False
        self._ntp_owner = None
        self._busy = None
        self._bank_refs = {}
        self._cotangents = {}

    @property
    def pool(self):
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        return self._pool

    @property
    def capture_stream(self):
        if self._capture_stream is None:
            self._capture_stream = torch.cuda.Stream(device=self.device)
        return self._capture_stream

    def register(self, owner):
        if owner not in self.members:
            key = getattr(owner, 'cotangent_key', None)
            if key is not None:
                self._bank_refs[key] = self._bank_refs.get(key, 0) + 1
        self.members.add(owner)
        owner.pool_lease = self
        return owner

    def unregister(self, owner):
        owner.assert_reusable()
        if self._ntp or self._busy is not None:
            raise RuntimeError('cannot retire an active shared-pool member')
        if owner in self.members:
            key = getattr(owner, 'cotangent_key', None)
            if key is not None:
                self._bank_refs[key] -= 1
                if not self._bank_refs[key]:
                    del self._bank_refs[key]
                    self._cotangents.pop(key, None)
        self.members.discard(owner)
        owner.pool_lease = None
        if not self.members:
            # The opaque token owns no allocator reservation. Actual graphs keep
            # their pool alive until the coordinator's quiescent release.
            self._pool = self._capture_stream = None
            self._cotangents.clear()

    def owner_pinned(self, owner):
        return self._ntp or (self._busy is not None and self._busy[1] is owner)

    def _assert_backwards_complete(self):
        for ctx in self.contexts:
            try:
                ctx.saved_tensors
            except RuntimeError:
                continue
            raise RuntimeError('shared-pool backward is unfinished or retained')
        for owner in self.members:
            owner.assert_reusable()

    def idle(self):
        if self._ntp or self._busy is not None:
            raise RuntimeError('shared-pool NTP/backward/optimizer or sibling operation is active')
        self._assert_backwards_complete()

    def check_member(self, owner):
        if self._ntp:
            if owner is not self._ntp_owner or not torch.is_grad_enabled():
                raise RuntimeError('sibling replay while NTP/backward/optimizer is active')
        elif self._busy is not None and self._busy != ('reward', owner):
            raise RuntimeError('sibling shared-pool operation is active')

    def handoff(self, stream=None):
        stream = torch.cuda.current_stream(self.device) if stream is None else stream
        if self._event is not None and stream != self._stream:
            stream.wait_event(self._event)
        self._stream = stream
        return stream

    def _record_completion(self):
        self._stream = torch.cuda.current_stream(self.device)
        if self._event is None:
            self._event = torch.cuda.Event()
        self._event.record(self._stream)

    @contextmanager
    def reward(self, owner=None):
        self.idle()
        self.handoff()
        self._busy = ('reward', owner)
        # Strong references cover enqueue plus the mandatory independent copy.
        retained = () if owner is None else (owner, *owner.producer_chain())
        try:
            yield
            self._record_completion()
        finally:
            self._busy = None
            del retained

    @contextmanager
    def capture(self):
        self.idle()
        self.handoff()
        self._busy = ('capture', None)
        self._trimmed = False
        try:
            yield
            self._record_completion()
        finally:
            self._busy = None

    def prepare_capture(self):
        if self._busy != ('capture', None):
            raise RuntimeError('capture trimming requires an approved capture scope')
        if self._trimmed:
            return
        self._assert_backwards_complete()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        self._trimmed = True

    def acquire_ntp(self, owner=None):
        self.idle()
        self.handoff()
        self._ntp = True
        self._ntp_owner = owner

    def track_ntp(self, values):
        """Pin native retained-backward too, not only captured-owner contexts."""
        if not self._ntp:
            raise RuntimeError('acquire the NTP lease before its forward')
        single = isinstance(values, torch.Tensor)
        tensors = (values,) if single else tuple(values)
        if torch.is_grad_enabled() and any(value.requires_grad for value in tensors):
            outputs = _PoolBackward.apply(self, *tensors)
            return outputs[0] if single else outputs
        return values

    def stats(self):
        return dict(members=len(self.members), ntp_active=self._ntp,
                    operation=None if self._busy is None else self._busy[0],
                    pool=None if self._pool is None else list(self._pool))

    def complete_step(self):
        # Call only after upstream backward and optimizer consumption have been
        # submitted on the ordered stream. Failed/retained backward stays leased.
        self._assert_backwards_complete()
        self._record_completion()
        self._ntp = False
        self._ntp_owner = None
