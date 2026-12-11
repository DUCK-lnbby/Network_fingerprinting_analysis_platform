from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Callable

import numpy as np

from .config import DATASET_DIR
from .dataset import store
from .models import load as load_model


def baseline_path(dataset: str, model: str) -> Path:
    return DATASET_DIR / f"{dataset}_{model}_baseline.npz"


def _softmax_stats(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(axis=1, keepdims=True)
    top2 = np.sort(p, axis=1)[:, -2:]
    return top2[:, -1].astype(np.float32), (top2[:, -1] - top2[:, 0]).astype(np.float32)


def load_baseline(dataset: str, model: str) -> dict | None:
    """Baseline = this model's predictions on the untouched samples."""
    path = baseline_path(dataset, model)
    if not path.exists():
        return None
    d = np.load(path, allow_pickle=False)
    return {
        "pred": d["pred"].astype(np.int16),
        "prob": d["prob"].astype(np.float32),
        "margin": d["margin"].astype(np.float32),
    }


def build(
    dataset: str,
    model: str,
    batch: int = 2,
    progress: Callable[[int, int], None] | None = None,
) -> dict:
    ds = store.get(dataset)
    predictor = load_model(model)
    preds: list[np.ndarray] = []
    probs: list[np.ndarray] = []
    margins: list[np.ndarray] = []
    t0 = time.time()
    for i in range(0, ds.n, 16):
        logits = predictor.predict(ds.X[i : i + 16], batch=batch)
        p, m = _softmax_stats(logits)
        preds.append(logits.argmax(1).astype(np.int16))
        probs.append(p)
        margins.append(m)
        if progress:
            progress(min(i + 16, ds.n), ds.n)

    out = {
        "pred": np.concatenate(preds),
        "prob": np.concatenate(probs),
        "margin": np.concatenate(margins),
    }
    path = baseline_path(dataset, model)
    np.savez_compressed(path, **out)
    acc = float((out["pred"] == ds.y).mean())
    print(f"[baseline] {dataset}/{model}: acc={acc:.4f} n={ds.n} in {time.time()-t0:.1f}s -> {path}")
    return {**out, "acc": acc}


def main() -> None:
    ap = argparse.ArgumentParser(description="Precompute baseline predictions")
    ap.add_argument("--dataset", default="100acc")
    ap.add_argument("--model", default="MBTN")
    ap.add_argument("--batch", type=int, default=2)
    args = ap.parse_args()

    def report(done: int, total: int) -> None:
        if done % 160 == 0 or done == total:
            print(f"  {done}/{total}", flush=True)

    build(args.dataset, args.model, batch=args.batch, progress=report)


if __name__ == "__main__":
    main()
