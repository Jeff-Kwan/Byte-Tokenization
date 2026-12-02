"""Explicit adapter contracts; no model, key layout, or entry layout assumptions."""
from dataclasses import dataclass


@dataclass(frozen=True)
class TensorSpec:
    device: object
    dtype: object
    shape: tuple
    strides: tuple
    requires_grad: bool = False

    def stride(self):return self.strides

    @classmethod
    def contiguous(cls,device,dtype,shape,requires_grad=False):
        stride=1;strides=[]
        for size in reversed(shape):strides.append(stride);stride*=max(1,size)
        return cls(device,dtype,tuple(shape),tuple(reversed(strides)),requires_grad)


@dataclass(frozen=True)
class Allocation:
    capacity: tuple
    semantic: tuple = ()
    staging_bytes: int = 0


@dataclass(frozen=True)
class Resources:
    owner: object = None
    dependencies: tuple = ()
    tensors: tuple = ()
    pools: tuple = ()
    shared_tensors: tuple = ()
