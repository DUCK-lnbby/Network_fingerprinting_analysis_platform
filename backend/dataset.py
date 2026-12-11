from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import DATASET_DIR, DEFAULT_DATASET


class Dataset:
    def __init__(self, name: str, path: Path) -> None:
        data = np.load(path, allow_pickle=False)
        self.name = name
        self.X = np.ascontiguousarray(data["X"], dtype=np.float32)
        self.y = np.asarray(data["y"], dtype=np.int64)
        if self.X.ndim != 2:
            raise ValueError(f"{path.name}: X must be 2-D, got {self.X.shape}")
        if self.X.shape[0] != self.y.shape[0]:
            raise ValueError(f"{path.name}: X/y length mismatch")
        self.lengths = np.count_nonzero(self.X, axis=1).astype(np.int32)
        self.n, self.dim = self.X.shape

    def sample(self, index: int) -> np.ndarray:
        if not 0 <= index < self.n:
            raise IndexError(f"index {index} out of range [0, {self.n})")
        return self.X[index]

    def meta(self) -> dict:
        classes = np.unique(self.y)
        counts = np.bincount(self.y, minlength=int(self.y.max()) + 1) if self.n else np.array([0])
        present = [int(c) for c in classes]
        return {
            "name": self.name,
            "n": self.n,
            "dim": self.dim,
            "classes": len(present),
            "class_min": present[0] if present else 0,
            "class_max": present[-1] if present else 0,
            "class_counts": [int(counts[c]) for c in present],
            "balanced": bool(self.n and len(set(int(counts[c]) for c in present)) == 1),
            "length_min": int(self.lengths.min()) if self.n else 0,
            "length_max": int(self.lengths.max()) if self.n else 0,
            "value_min": float(self.X.min()) if self.n else 0.0,
            "value_max": float(self.X.max()) if self.n else 0.0,
        }

    def rows(self, offset: int = 0, limit: int = 100, label: int | None = None) -> list[dict]:
        if label is None:
            idx = np.arange(offset, min(offset + limit, self.n))
        else:
            idx = np.flatnonzero(self.y == label)[offset : offset + limit]
        return [
            {"index": int(i), "label": int(self.y[i]), "length": int(self.lengths[i])}
            for i in idx
        ]


class DatasetStore:
    def __init__(self, root: Path = DATASET_DIR) -> None:
        self.root = Path(root)
        self._cache: dict[str, Dataset] = {}

    def names(self) -> list[str]:
        if not self.root.exists():
            return []
        return sorted(p.stem for p in self.root.glob("*.npz") if not p.stem.endswith("_baseline"))

    def path_of(self, name: str) -> Path:
        return self.root / f"{name}.npz"

    def get(self, name: str = DEFAULT_DATASET) -> Dataset:
        if name in self._cache:
            return self._cache[name]
        path = self.path_of(name)
        if not path.exists():
            raise FileNotFoundError(f"dataset not found: {path}")
        ds = Dataset(name, path)
        self._cache[name] = ds
        return ds


store = DatasetStore()
