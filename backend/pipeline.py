from __future__ import annotations

from typing import Any

import numpy as np

from . import ops


def sample_rng(seed: int, index: int) -> np.random.Generator:
    """One deterministic RNG per (seed, sample) so re-runs are reproducible."""
    return np.random.default_rng(np.random.SeedSequence([int(seed) & 0xFFFFFFFF, int(index)]))


def apply_ops(
    x: np.ndarray, specs: list[dict[str, Any]], seed: int, index: int
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    rng = sample_rng(seed, index)
    cur = x
    details: list[dict[str, Any]] = []
    for spec in specs or []:
        if not spec.get("enabled", True):
            continue
        op = ops.get(spec["name"])
        params = op.sanitize(spec.get("params"))
        cur, info = op.apply(cur, rng, params)
        details.append({"name": op.name, "params": params, "info": info})
    return cur, details


def changed_range(a: np.ndarray, b: np.ndarray) -> dict[str, int]:
    diff = np.flatnonzero(a != b)
    if diff.size == 0:
        return {"count": 0, "first": -1, "last": -1}
    return {"count": int(diff.size), "first": int(diff[0]), "last": int(diff[-1])}
