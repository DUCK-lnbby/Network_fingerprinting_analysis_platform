from __future__ import annotations

from typing import Any

import numpy as np

from .base import Op, Param, active_length, signed_magnitude

# 0 是补零哨兵：序列里的 0 既可能是 padding，也可能是丢失方向的包。任何有效包的时间戳
# 都必须严格大于 0，否则和 padding 撞在一起。留 1 µs 的余量保证“严格大于”。
MIN_TIMESTAMP = 1e-3


class ShiftOp(Op):
    """时间戳平移：所有时间戳同时加一个常数（物理含义：整条流量延后到达）。

    X 的元素是 ±t，符号承载方向，且 0 被用作补零标记。因此平移后必须满足：
    每个有效包的时间戳都 > 0。由于 |t| 单调不减，最小值就是首包，所以可行下界是
    -t_first（不含），负向平移被限制在首包之上，而不是把值压到 0。
    """

    name = "shift"
    label = "时间戳平移"
    desc = "每个包的时间戳同时加上 offset（ms）。负向平移受首包限制：结果必须 > 0，因为 0 是补零标记，时间戳落到 0 会和 padding 混淆。"
    params = (Param("offset", "位移", "int", 50, -500, 500, 10, "ms", neutral=0),)

    def apply(
        self, x: np.ndarray, rng: np.random.Generator, p: dict[str, Any]
    ) -> tuple[np.ndarray, dict[str, Any]]:
        n = active_length(x)
        out = x.copy()
        requested = int(p["offset"])
        if n == 0:
            return out, {"requested": requested, "applied": 0.0, "first_t": 0.0}

        seg64 = x[:n].astype(np.float64)
        mag = np.abs(seg64)
        first_t = float(mag.min())
        lower = -first_t + MIN_TIMESTAMP
        applied = max(float(requested), lower)
        if abs(applied) < 0.5:
            # 亚毫秒平移没有物理意义，按 0 处理，避免产生无意义的 diff
            applied = 0.0
        out[:n] = signed_magnitude(seg64, mag + applied).astype(x.dtype)

        info: dict[str, Any] = {
            "requested": requested,
            "applied": round(applied, 2),
            "first_t": round(first_t, 3),
            "limited": abs(applied - requested) >= 0.5,
        }
        if info["limited"]:
            info["note"] = (
                f"首包时间戳仅 {first_t:.2f} ms，负向最多移到 {MIN_TIMESTAMP:.3f} ms"
                f"（0 是补零标记，等于 0 会和 padding 混淆），实际平移 {applied:.1f} ms"
            )
        return out, info
