"""Explicit adapter contracts; no model, key layout, or entry layout assumptions."""
from dataclasses import dataclass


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
