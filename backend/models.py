from __future__ import annotations

import json
import threading
from typing import Any

from .config import DEFAULT_MODEL, MODEL_ROOT, manifest_path, onnx_path
from .inference import Predictor

_lock = threading.Lock()
_cache: dict[str, Predictor] = {}


def ids() -> list[str]:
    """Model ids whose folder actually contains an onnx file."""
    if not MODEL_ROOT.exists():
        return []
    return sorted(p.name for p in MODEL_ROOT.iterdir() if (p / "model.onnx").is_file())


def manifest(model_id: str) -> dict[str, Any] | None:
    path = manifest_path(model_id)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def listing() -> list[dict[str, Any]]:
    """Every folder under models/, including the ones still waiting for a file."""
    if not MODEL_ROOT.exists():
        return []
    out = []
    for d in sorted(MODEL_ROOT.iterdir()):
        if not d.is_dir() or d.name.startswith("."):
            continue
        ready = (d / "model.onnx").is_file()
        out.append(
            {
                "id": d.name,
                "ready": ready,
                "manifest": manifest(d.name) if ready else None,
            }
        )
    return out


def default_id() -> str:
    available = ids()
    if DEFAULT_MODEL in available:
        return DEFAULT_MODEL
    return available[0] if available else DEFAULT_MODEL


def load(model_id: str) -> Predictor:
    if model_id not in ids():
        raise FileNotFoundError(f"模型未就绪：{onnx_path(model_id)}")
    with _lock:
        if model_id not in _cache:
            _cache[model_id] = Predictor(onnx_path(model_id))
        return _cache[model_id]
