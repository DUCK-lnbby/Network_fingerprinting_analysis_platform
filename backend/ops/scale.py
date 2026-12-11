from __future__ import annotations

from typing import Any

import numpy as np

from .base import Op, Param, active_length, signed_magnitude


class ScaleOp(Op):
    """时间缩放：以首包为基准，把所有包间隔等比例放大或缩小。

    直接乘绝对时间戳会把首包时刻一起放大（等于凭空挪动流的起点）。这里锚定首包，
    只缩放间隔：t'_i = t_0 + factor * (t_i - t_0)，因此

    - 每个间隔等比例变化，间隔之间的比例关系完全保留（“尊重原本的间隔”）；
    - 方向序列逐位不变——第 i 个包仍然在第 i 位，符号原样保留；
    - 首包时刻不变，时间戳仍然严格大于 0 且单调不减。
    """

    name = "scale"
    label = "时间缩放"
    desc = "以首包为基准等比例缩放所有包间隔（factor > 1 变慢，< 1 变快）。方向序列与包顺序不变，首包时刻不变。"
    params = (Param("factor", "缩放因子", "float", 1.2, 0.5, 1.5, 0.05, "×", neutral=1.0),)

    def apply(
        self, x: np.ndarray, rng: np.random.Generator, p: dict[str, Any]
    ) -> tuple[np.ndarray, dict[str, Any]]:
        n = active_length(x)
        out = x.copy()
        f = float(p["factor"])
        info: dict[str, Any] = {"factor": f, "order_preserved": True}
        if n == 0:
            info["first_t"] = 0.0
            return out, info

        seg64 = x[:n].astype(np.float64)
        mag = np.abs(seg64)
        first = float(mag[0])
        out[:n] = signed_magnitude(seg64, first + f * (mag - first)).astype(x.dtype)
        info["first_t"] = round(first, 3)
        info["duration"] = round(float(np.abs(out[n - 1])), 3)
        return out, info
