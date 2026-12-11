from __future__ import annotations

import threading

import numpy as np
import onnxruntime as ort

from .config import MAX_BATCH


class Predictor:
    """Thin ONNX wrapper.

    Attention memory grows with batch * heads * L^2, so batches are capped hard:
    L=5000 costs ~0.8 GB of buffer per sample.
    """

    def __init__(self, model_path, providers: list[str] | None = None) -> None:
        self.model_path = str(model_path)
        available = ort.get_available_providers()
        if providers:
            use = [p for p in providers if p in available]
        else:
            use = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
            use = use or ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(self.model_path, providers=use)
        self.input_name = self.session.get_inputs()[0].name
        self.lock = threading.Lock()

    def predict(self, X: np.ndarray, batch: int = 2) -> np.ndarray:
        X = np.ascontiguousarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X[None, :]
        bs = max(1, min(MAX_BATCH, int(batch), X.shape[0]))
        chunks: list[np.ndarray] = []
        for i in range(0, X.shape[0], bs):
            with self.lock:
                out = self.session.run(None, {self.input_name: X[i : i + bs]})[0]
            chunks.append(np.asarray(out, dtype=np.float32))
        return np.concatenate(chunks, axis=0)
