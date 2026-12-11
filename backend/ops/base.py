from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Param:
    key: str
    label: str
    type: str  # "int" | "float" | "select"
    default: Any
    min: float | None = None
    max: float | None = None
    step: float | None = None
    unit: str = ""
    options: tuple[dict[str, Any], ...] = ()
    neutral: float | None = None  # value that means "no perturbation", marked on the slider


class Op:
    """A perturbation operator over one flow.

    The sequence is `x[i] = ±t_i`, where `t_i` is the packet timestamp (ms since
    flow start) and the sign encodes direction. `|x|` is therefore non-decreasing
    over the active region, and every operator here must preserve that invariant.
    Trailing zeros are padding; `active_length` marks where real packets end.
    """

    name: str = ""
    label: str = ""
    desc: str = ""
    params: tuple[Param, ...] = ()
    ui: str = ""  # optional renderer hint for the frontend, e.g. "dual-range"
    ui_keys: tuple[str, ...] = ()

    def defaults(self) -> dict[str, Any]:
        return {p.key: p.default for p in self.params}

    def sanitize(self, raw: dict[str, Any] | None) -> dict[str, Any]:
        raw = raw or {}
        out = self.defaults()
        for p in self.params:
            if p.key not in raw or raw[p.key] is None:
                continue
            v = raw[p.key]
            try:
                if p.type == "select":
                    allowed = {o["value"] for o in p.options}
                    if v in allowed:
                        out[p.key] = v
                elif p.type == "int":
                    iv = int(round(float(v)))
                    if p.min is not None:
                        iv = max(int(p.min), iv)
                    if p.max is not None:
                        iv = min(int(p.max), iv)
                    out[p.key] = iv
                else:
                    fv = float(v)
                    if p.min is not None:
                        fv = max(float(p.min), fv)
                    if p.max is not None:
                        fv = min(float(p.max), fv)
                    out[p.key] = fv
            except (TypeError, ValueError):
                continue
        return out

    def apply(
        self, x: np.ndarray, rng: np.random.Generator, p: dict[str, Any]
    ) -> tuple[np.ndarray, dict[str, Any]]:
        raise NotImplementedError

    def schema(self) -> dict[str, Any]:
        params = []
        for p in self.params:
            item: dict[str, Any] = {
                "key": p.key,
                "label": p.label,
                "type": p.type,
                "default": p.default,
                "unit": p.unit,
            }
            if p.min is not None:
                item["min"] = p.min
            if p.max is not None:
                item["max"] = p.max
            if p.step is not None:
                item["step"] = p.step
            if p.options:
                item["options"] = [dict(o) for o in p.options]
            if p.neutral is not None:
                item["neutral"] = p.neutral
            params.append(item)
        out: dict[str, Any] = {
            "name": self.name,
            "label": self.label,
            "desc": self.desc,
            "params": params,
        }
        if self.ui:
            out["ui"] = self.ui
            out["ui_keys"] = list(self.ui_keys)
        return out


def active_length(x: np.ndarray) -> int:
    """Index just past the last real packet (trailing zeros are padding)."""
    nz = np.flatnonzero(x)
    return int(nz[-1]) + 1 if nz.size else 0


def signed_magnitude(seg: np.ndarray, mag: np.ndarray) -> np.ndarray:
    """Rebuild ±timestamp values from magnitudes, keeping each packet's direction.

    A value of exactly 0 carries no direction, so it stays 0 (that only happens
    for packets stamped at t=0, which sit at the head of the flow).
    """
    return np.sign(seg) * mag


def is_monotonic(x: np.ndarray, tol: float = 1e-6) -> bool:
    """True when |x| never decreases across the active region (valid timestamp series)."""
    n = active_length(x)
    if n < 2:
        return True
    mag = np.abs(x[:n])
    return bool(np.all(np.diff(mag) >= -tol))
