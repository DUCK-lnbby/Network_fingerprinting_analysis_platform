from __future__ import annotations

from .base import Op, Param, active_length, is_monotonic
from .inject import InjectOp
from .jitter import JitterOp
from .scale import ScaleOp
from .shift import ShiftOp
from .truncate import TruncateOp

# Application order is the registry order.
_OPS: tuple[Op, ...] = (ShiftOp(), JitterOp(), ScaleOp(), TruncateOp(), InjectOp())
REGISTRY: dict[str, Op] = {op.name: op for op in _OPS}


def get(name: str) -> Op:
    if name not in REGISTRY:
        raise KeyError(f"unknown op: {name}")
    return REGISTRY[name]


def schemas() -> list[dict]:
    return [op.schema() for op in _OPS]


__all__ = [
    "Op",
    "Param",
    "REGISTRY",
    "active_length",
    "get",
    "is_monotonic",
    "schemas",
]
