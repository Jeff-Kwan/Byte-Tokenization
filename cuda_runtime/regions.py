"""Named captured regions and shared forward-only staging.

Model adapters supply callables, prepared resources and optional padding writers.
This module owns no routing or architecture equations.
"""
from dataclasses import dataclass
import torch
from cuda_runtime.lifetime import OwnedReplay
from cuda_runtime.spec import Resources
from cuda_runtime.staging import BorrowedInputs
from cuda_runtime.accounting import graph_pools


def retained_tensors(values):
    pending = [values]
    result, seen = [], set()
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, torch.Tensor):
            result.append(value)
        elif isinstance(value, OwnedReplay):
            continue
        elif isinstance(value, (tuple, list)):
            pending.extend(value)
        elif isinstance(value, dict):
            pending.extend(value.values())
        elif hasattr(value, 'as_tuple'):
            pending.extend(value.as_tuple())
    return tuple(result)


@dataclass
class TrainingEntry:
    owner: OwnedReplay
    resources: tuple = ()
    module: object = None

    def inventory(self):
        return training_resources(self.owner, self.resources)


def training_resources(owner, extra=()):
    tensors = getattr(owner, 'static_tensors', getattr(owner, 'static_inputs', ()))
    return Resources(owner=owner, dependencies=getattr(owner, 'producers', ()),
        tensors=(*tensors, *retained_tensors((owner.resources, extra))),
        pools=graph_pools(getattr(owner, 'graphs', ())))


@dataclass
class ForwardEntry:
    graph: object
    inputs: tuple
    output: object
    resources: tuple = ()
    module: object = None
    contract: object = None

    @classmethod
    def capture(cls, function, inputs, *, static=None, resources=(), module=None,
                borrowed=None, dtype=None, stage=None):
        from cuda_runtime.capture import capture_forward
        bindings = borrowed or {}
        contract = BorrowedInputs.capture(inputs, bindings)
        if static is None:
            static = tuple(x.detach() if i in bindings else x.detach().clone()
                           for i, x in enumerate(inputs))
        entry = cls(None, tuple(static), None, tuple(resources), module, contract)
        entry.stage(inputs, stage)
        entry.graph, entry.output = capture_forward(function, entry.inputs, dtype=dtype)
        return entry

    def stage(self, inputs, writer=None):
        # Check all aliases before the first write, including adapter writers.
        if self.contract is None:
            raise RuntimeError('replay has no capture-time input contract')
        self.contract.check(inputs)
        if writer is not None:
            writer(self.inputs, inputs, self.contract)
            return
        borrowed = {i for i, _, _ in self.contract.borrowed}
        for i, (dst, src) in enumerate(zip(self.inputs, inputs)):
            if i not in borrowed and dst.data_ptr() != src.data_ptr():
                dst.copy_(src)

    def replay(self, inputs, writer=None):
        self.stage(inputs, writer)
        self.graph.replay()
        return self.output

    def inventory(self):
        return Resources(dependencies=tuple(x for x in self.resources if isinstance(x, OwnedReplay)),
            tensors=(*self.inputs, *retained_tensors(self.resources)), pools=graph_pools((self.graph,)))
