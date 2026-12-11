from __future__ import annotations

import asyncio
import json

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from . import ops as ops_mod
from .baselines import load_baseline
from .config import DEFAULT_DATASET
from .dataset import store
from .jobs import SEC_PER_SAMPLE, manager, softmax_stats
from .models import default_id, ids as model_ids, listing as model_listing, load as load_model
from .ops import active_length, is_monotonic
from .pipeline import apply_ops, changed_range

router = APIRouter(prefix="/api")


def _dataset(name: str | None):
    try:
        return store.get(name or DEFAULT_DATASET)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _model(model_id: str | None) -> str:
    resolved = model_id or default_id()
    if resolved not in model_ids():
        raise HTTPException(
            status_code=503,
            detail=f"模型 {resolved} 未就绪：请把 model.onnx 放到 models/{resolved}/ 下",
        )
    return resolved


@router.get("/health")
def health() -> dict:
    return {"ok": True}


@router.get("/models")
def models() -> dict:
    return {"items": model_listing(), "default": default_id()}


@router.get("/datasets")
def datasets() -> dict:
    return {"items": [{"name": n} for n in store.names()], "default": DEFAULT_DATASET}


@router.get("/dataset/meta")
def dataset_meta(name: str | None = None, model: str | None = None) -> dict:
    ds = _dataset(name)
    model_id = _model(model)
    meta = ds.meta()
    base = load_baseline(ds.name, model_id)
    meta["model"] = model_id
    meta["baseline_cached"] = base is not None
    meta["baseline_acc"] = (
        round(float((base["pred"] == ds.y).mean()), 4) if base is not None else None
    )
    return meta


@router.get("/samples")
def samples(
    name: str | None = None,
    offset: int = Query(0, ge=0),
    limit: int = Query(200, ge=1, le=2000),
    label: int | None = None,
) -> dict:
    ds = _dataset(name)
    return {"items": ds.rows(offset, limit, label), "total": ds.n}


@router.get("/ops")
def ops_schema() -> dict:
    return {"items": ops_mod.schemas()}


@router.post("/perturb/preview")
async def preview(request: Request) -> dict:
    body = await request.json()
    ds = _dataset(body.get("dataset"))
    index = int(body.get("index", 0))
    if not 0 <= index < ds.n:
        raise HTTPException(status_code=400, detail=f"index {index} out of range")
    model_id = _model(body.get("model"))
    seed = int(body.get("seed", 42))
    specs = body.get("ops") or []

    x = ds.sample(index)
    x2, details = apply_ops(x, specs, seed, index)
    out = {
        "index": index,
        "label": int(ds.y[index]),
        "length": int(ds.lengths[index]),
        "active_len": int(active_length(x)),
        # 6 位小数：时间戳以 ms 计，首包常在 1e-6 ms 量级，4 位会被舍入成 0 而看不出平移
        "x": np.round(x, 6).tolist(),
        "x2": np.round(x2, 6).tolist(),
        "diff": changed_range(x, x2),
        "monotonic_before": is_monotonic(x),
        "monotonic_after": is_monotonic(x2),
        "identity": bool(np.array_equal(x, x2)),
        "directions_unchanged": bool(np.array_equal(np.sign(x), np.sign(x2))),
        "notes": [d["info"]["note"] for d in details if d["info"].get("note")],
        "details": details,
    }

    if body.get("predict"):
        predictor = load_model(model_id)
        base = load_baseline(ds.name, model_id)
        l1 = predictor.predict(x2, batch=1)[0]
        p1, m1 = softmax_stats(l1)
        if base is not None:
            p0 = float(base["prob"][index])
            m0 = float(base["margin"][index])
            y0 = int(base["pred"][index])
        else:
            l0 = predictor.predict(x, batch=1)[0]
            p0, m0 = softmax_stats(l0)
            y0 = int(np.argmax(l0))
        out["pred"] = {
            "y0": y0,
            "y1": int(np.argmax(l1)),
            "p0": round(p0, 4),
            "p1": round(p1, 4),
            "m0": round(m0, 4),
            "m1": round(m1, 4),
        }
    return out


@router.post("/experiment")
async def create_experiment(request: Request) -> dict:
    body = await request.json()
    ds = _dataset(body.get("dataset"))
    model_id = _model(body.get("model"))
    specs = body.get("ops") or []
    seed = int(body.get("seed", 42))
    batch = int(body.get("batch", 2))

    if body.get("all"):
        indices = list(range(ds.n))
    elif body.get("indices"):
        indices = sorted({int(i) for i in body["indices"]})
    else:
        raise HTTPException(status_code=400, detail="select at least one sample")

    bad = [i for i in indices if not 0 <= i < ds.n]
    if bad:
        raise HTTPException(status_code=400, detail=f"indices out of range: {bad[:5]}")
    # identity=True 允许“无扰动”跑一遍基线（同类分析页用来观察原始序列表现）
    if not body.get("identity") and not any(s.get("enabled", True) for s in specs):
        raise HTTPException(status_code=400, detail="enable at least one operator")

    job = manager.create(ds.name, model_id, indices, specs, seed, batch)
    manager.start(job)
    cached = load_baseline(ds.name, model_id) is not None
    return {
        "job_id": job.id,
        "total": len(indices),
        "model": model_id,
        "est_seconds": round(len(indices) * SEC_PER_SAMPLE * (1 if cached else 2), 1),
    }


@router.post("/experiment/{job_id}/cancel")
def cancel(job_id: str) -> dict:
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    job.cancel.set()
    return {"ok": True}


@router.get("/experiment/{job_id}")
def job_state(job_id: str, cursor: int = 0) -> dict:
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    events, next_cursor = job.snapshot(cursor)
    return {"id": job.id, "status": job.status, "events": events, "cursor": next_cursor}


@router.get("/experiment/{job_id}/stream")
async def stream(job_id: str) -> StreamingResponse:
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")

    async def gen():
        cursor = 0
        idle = 0
        while True:
            events, cursor = job.snapshot(cursor)
            for ev in events:
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                if ev["type"] in ("done", "error", "cancelled"):
                    return
            if events:
                idle = 0
            else:
                idle += 1
                if idle > 1800:  # ~15 min silence safety valve
                    return
            await asyncio.sleep(0.25)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
