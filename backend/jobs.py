from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .baselines import load_baseline
from .dataset import store
from .models import load as load_model
from .pipeline import apply_ops

SEC_PER_SAMPLE = 0.70


@dataclass
class Job:
    id: str
    dataset: str
    model: str
    indices: list[int]
    ops: list[dict[str, Any]]
    seed: int
    batch: int
    status: str = "pending"
    events: list[dict[str, Any]] = field(default_factory=list)
    summary: dict[str, Any] | None = None
    cancel: threading.Event = field(default_factory=threading.Event)
    finish_event: threading.Event = field(default_factory=threading.Event)
    t0: float = field(default_factory=time.time)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def emit(self, ev: dict[str, Any]) -> None:
        with self._lock:
            self.events.append(ev)

    def snapshot(self, cursor: int = 0) -> tuple[list[dict[str, Any]], int]:
        with self._lock:
            return list(self.events[cursor:]), len(self.events)


class JobManager:
    def __init__(self, keep: int = 20) -> None:
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._keep = keep
        self._lock = threading.Lock()

    def create(
        self, dataset: str, model: str, indices: list[int], ops: list[dict], seed: int, batch: int
    ) -> Job:
        job = Job(
            id=uuid.uuid4().hex[:12],
            dataset=dataset,
            model=model,
            indices=indices,
            ops=ops,
            seed=int(seed),
            batch=int(batch),
        )
        with self._lock:
            self._jobs[job.id] = job
            self._order.append(job.id)
            while len(self._order) > self._keep:
                self._jobs.pop(self._order.pop(0), None)
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def start(self, job: Job) -> None:
        threading.Thread(target=self._run, args=(job,), daemon=True).start()

    def _run(self, job: Job) -> None:
        try:
            self._execute(job)
        except Exception as exc:  # surfaced to the UI instead of a 500
            job.status = "error"
            job.emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        finally:
            job.finish_event.set()

    def _execute(self, job: Job) -> None:
        ds = store.get(job.dataset)
        baseline = load_baseline(job.dataset, job.model)
        predictor = load_model(job.model)
        total = len(job.indices)
        need_baseline = baseline is None
        est = total * SEC_PER_SAMPLE * (2 if need_baseline else 1)
        job.status = "running"
        job.emit(
            {
                "type": "start",
                "job_id": job.id,
                "dataset": job.dataset,
                "model": job.model,
                "total": total,
                "seed": job.seed,
                "ops": job.ops,
                "baseline_cached": not need_baseline,
                "est_seconds": round(est, 1),
            }
        )

        rows: list[dict[str, Any]] = []
        notes: list[str] = []
        started = time.time()
        for k, idx in enumerate(job.indices):
            if job.cancel.is_set():
                job.status = "cancelled"
                job.emit({"type": "cancelled", "done": k, "total": total})
                break

            x = ds.sample(int(idx))
            x2, details = apply_ops(x, job.ops, job.seed, int(idx))
            for d in details:
                note = d["info"].get("note")
                if note and note not in notes and len(notes) < 3:
                    notes.append(note)
            t1 = time.time()
            logits = predictor.predict(x2, batch=1)[0]
            p1 = softmax_stats(logits)
            y1 = int(np.argmax(logits))
            elapsed_ms = (time.time() - t1) * 1000.0

            if need_baseline:
                base_logits = predictor.predict(x, batch=1)[0]
                y0 = int(np.argmax(base_logits))
                p0 = softmax_stats(base_logits)
            else:
                y0 = int(baseline["pred"][idx])
                p0 = (float(baseline["prob"][idx]), float(baseline["margin"][idx]))

            row = {
                "index": int(idx),
                "y": int(ds.y[idx]),
                "y0": y0,
                "y1": y1,
                "p0": round(p0[0], 4),
                "p1": round(p1[0], 4),
                "m0": round(p0[1], 4),
                "m1": round(p1[1], 4),
                "flipped": bool(y0 != y1),
                "hit0": bool(y0 == ds.y[idx]),
                "hit1": bool(y1 == ds.y[idx]),
                "ms": round(elapsed_ms, 1),
                "ops": [d["name"] for d in details],
            }
            rows.append(row)
            job.emit({"type": "sample", "row": row})

            if k % 10 == 9 or k == total - 1:
                done = k + 1
                speed = (time.time() - started) / done
                job.emit(
                    {
                        "type": "progress",
                        "done": done,
                        "total": total,
                        "eta_seconds": round(max(0.0, (total - done) * speed), 1),
                    }
                )

        if job.status == "running":
            job.status = "done"

        summary = summarize(job, rows, ds, total)
        summary["notes"] = notes
        job.summary = summary
        job.emit({"type": "done", "summary": summary})


def softmax_stats(logits: np.ndarray) -> tuple[float, float]:
    z = logits - logits.max()
    e = np.exp(z)
    p = e / e.sum()
    top2 = np.sort(p)[-2:]
    return float(top2[-1]), float(top2[-1] - top2[0])


def summarize(job: Job, rows: list[dict[str, Any]], ds, total: int) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0, "total": total, "cancelled": job.status == "cancelled"}

    y = np.array([r["y"] for r in rows])
    y0 = np.array([r["y0"] for r in rows])
    y1 = np.array([r["y1"] for r in rows])
    p0 = np.array([r["p0"] for r in rows])
    p1 = np.array([r["p1"] for r in rows])
    m0 = np.array([r["m0"] for r in rows])
    m1 = np.array([r["m1"] for r in rows])

    hit0 = y0 == y
    hit1 = y1 == y
    classes = np.unique(y)
    per_class = [
        {
            "label": int(c),
            "n": int((y == c).sum()),
            "before": round(float(hit0[y == c].mean()), 4),
            "after": round(float(hit1[y == c].mean()), 4),
        }
        for c in classes
    ]

    return {
        "n": n,
        "total": total,
        "cancelled": job.status == "cancelled",
        "acc_before": round(float(hit0.mean()), 4),
        "acc_after": round(float(hit1.mean()), 4),
        "flips": int((y0 != y1).sum()),
        "wrong_after": int((~hit1).sum()),
        "conf_drop": round(float(np.mean(p0 - p1)), 4),
        "margin_drop": round(float(np.mean(m0 - m1)), 4),
        "ms_per_sample": round(float(np.mean([r["ms"] for r in rows])), 1),
        "per_class": per_class,
        "seed": job.seed,
        "ops": job.ops,
        "dataset": job.dataset,
        "model": job.model,
        "elapsed": round(time.time() - job.t0, 1),
    }


manager = JobManager()
