"""Persistent output bindings and dependency retirement, independent of models."""
from dataclasses import dataclass
import gc
import weakref
import torch


@dataclass(frozen=True)
class TensorMetadata:
    device: object
    dtype: object
    shape: tuple
    stride: tuple
    offset: int
    storage: int
    pointer: int
    requires_grad: bool

    @classmethod
    def of(cls,tensor):
        return cls(tensor.device,tensor.dtype,tuple(tensor.shape),tuple(tensor.stride()),
                   tensor.storage_offset(),tensor.untyped_storage().data_ptr(),tensor.data_ptr(),tensor.requires_grad)


@dataclass(frozen=True)
class BufferBinding:
    owner: object
    slot: object
    metadata: TensorMetadata

    @property
    def key(self):
        # Owner identity is stable across executions. Execution validity is held
        # by OutputRegistry, and never enters a capture key.
        return self.owner.identity,self.slot,self.metadata


@dataclass(frozen=True)
class BorrowedInputs:
    """Capture-time aliases that a replay must read without staging writes.

    Snapshot actual inputs, not published producer metadata: a valid detached
    reward input intentionally has a different requires_grad flag. Storage tokens
    distinguish separate empty allocations whose data pointers are both zero.
    """
    count: int
    borrowed: tuple

    @classmethod
    def capture(cls, inputs, bindings):
        return cls(len(inputs), tuple((index, TensorMetadata.of(inputs[index]),
                    inputs[index].untyped_storage()._cdata) for index in bindings))

    def check(self, inputs):
        if len(inputs)!=self.count:
            raise RuntimeError('borrowed replay input count differs from capture')
        for index,metadata,storage in self.borrowed:
            value=inputs[index]
            if (not isinstance(value,torch.Tensor) or TensorMetadata.of(value)!=metadata
                    or value.untyped_storage()._cdata!=storage):
                raise RuntimeError(f'borrowed replay input {index} differs from captured storage/layout/dtype/gradient flags')


class OutputRegistry:
    def __init__(self):self.outputs={}
    def clear(self):self.outputs.clear()
    def publish(self,tensor,owner,slot):
        self.outputs[id(tensor)]=(weakref.ref(tensor),BufferBinding(owner,slot,TensorMetadata.of(tensor)))
    def retain(self,owners):
        self.outputs={key:value for key,value in self.outputs.items() if value[1].owner in owners}

    def borrow(self,inputs):
        result={}
        for i,tensor in enumerate(inputs):
            value=self.outputs.get(id(tensor))
            metadata=None
            if value is not None and value[0]() is tensor and value[1].metadata==TensorMetadata.of(tensor):
                result[i]=value[1]
            elif not tensor.requires_grad and tensor._base is None and tensor.numel()>0:
                # Reward adapters explicitly detach whole persistent outputs.
                # Support those read-only aliases, not arbitrary views/offsets.
                metadata=TensorMetadata.of(tensor)
                for ref,binding in self.outputs.values():
                    original=ref()
                    if original is not None and self.same_view(metadata,binding.metadata):
                        result[i]=binding;break
        return result

    @staticmethod
    def same_view(left,right):
        return (left.device,left.dtype,left.shape,left.stride,left.offset,left.storage,left.pointer)==(
                right.device,right.dtype,right.shape,right.stride,right.offset,right.storage,right.pointer)


def binding_key(borrowed):
    return tuple((i,binding.key) for i,binding in borrowed.items())


def retire_dependents(entries,resident,demand,owner=lambda entry:entry,*,collect=True):
    """Retain the existing sync/collection boundary; never retire live consumers."""
    stale=[key for key,entry in entries.items() if not owner(entry).in_use and
           any(p not in resident for p in getattr(owner(entry),'producers',()))]
    if stale:
        torch.cuda.synchronize()
        for key in stale:
            del entries[key];demand.forget(key)
        if collect:gc.collect();torch.cuda.empty_cache()
    return len(stale)
