from __future__ import annotations

from typing import Any

import numpy as np

from .base import Op, Param, active_length


class TruncateOp(Op):
    """截断：只保留指定的一段包，区间外清零。

    左右两个端点给出保留窗口（按包数量的比例），初始 0–1 覆盖全段。窗口内的包原样保留
    ——方向、时间戳都不动；窗口外的包清零，等价于“这段时间没观测到”。
    """

    name = "truncate"
    label = "截断"
    desc = "只保留左右滑块之间的那一段包，区间外清零。初始覆盖全段，可拖到任意位置。"
    params = (
        Param("start", "起点", "float", 0.0, 0.0, 1.0, 0.01, neutral=0.0),
        Param("end", "终点", "float", 1.0, 0.0, 1.0, 0.01, neutral=1.0),
    )
    ui = "dual-range"
    ui_keys = ("start", "end")

    def sanitize(self, raw: dict[str, Any] | None) -> dict[str, Any]:
        p = super().sanitize(raw)
        if p["start"] > p["end"]:
            p["start"], p["end"] = p["end"], p["start"]
        return p

    def apply(
        self, x: np.ndarray, rng: np.random.Generator, p: dict[str, Any]
    ) -> tuple[np.ndarray, dict[str, Any]]:
        n = active_length(x)
        a = int(round(n * float(p["start"])))
        b = int(round(n * float(p["end"])))
        a = max(0, min(a, n))
        b = max(a, min(b, n))

        out = np.zeros_like(x)
        out[a:b] = x[a:b]
        return out, {
            "start": round(float(p["start"]), 3),
            "end": round(float(p["end"]), 3),
            "kept": b - a,
            "total": n,
        }
