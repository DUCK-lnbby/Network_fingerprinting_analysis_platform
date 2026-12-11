from __future__ import annotations

from typing import Any

import numpy as np

from .base import Op, Param, active_length, signed_magnitude


class JitterOp(Op):
    """时间抖动：只扰动相邻包的到达间隔，方向顺序逐位不变。

    间隔扰动后按原总时长归一化，所以起止时刻不动、也不会累积成随机游走；在时间戳上
    直接加噪再用 cummax 会把被推到前面的包抬到前一个包的时刻，抹平间隔结构。
    """

    name = "jitter"
    label = "时间抖动"
    desc = "只扰动相邻包的到达间隔（ms），包的方向顺序完全不变；扰动后按总时长归一化，整条流的起止时刻不变。"
    params = (Param("sigma", "抖动强度", "float", 1.0, 0.0, 20.0, 0.5, "ms", neutral=0.0),)

    def apply(
        self, x: np.ndarray, rng: np.random.Generator, p: dict[str, Any]
    ) -> tuple[np.ndarray, dict[str, Any]]:
        n = active_length(x)
        out = x.copy()
        sigma = float(p["sigma"])
        if n < 3 or sigma <= 0:
            return out, {"sigma": sigma, "moved": 0, "order_preserved": True}

        seg64 = x[:n].astype(np.float64)
        mag = np.abs(seg64)
        intervals = np.diff(mag)
        noisy = np.maximum(0.0, intervals + rng.normal(0.0, sigma, intervals.size))

        total_before = float(intervals.sum())
        total_after = float(noisy.sum())
        if total_before > 0 and total_after > 0:
            noisy *= total_before / total_after

        new_mag = np.concatenate([[mag[0]], mag[0] + np.cumsum(noisy)])
        out[:n] = signed_magnitude(seg64, new_mag).astype(x.dtype)
        return out, {
            "sigma": sigma,
            "moved": int(np.count_nonzero(new_mag != mag)),
            "order_preserved": True,
            "duration": round(float(new_mag[-1]), 3),
        }
