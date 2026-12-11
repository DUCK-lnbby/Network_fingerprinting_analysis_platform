from __future__ import annotations

from typing import Any

import numpy as np

from .base import Op, Param, active_length


class InjectOp(Op):
    """虚拟包注入：在原始序列里插入伪造的包。

    伪造包的时间戳在原始时间跨度内随机、方向随机 ±1，与原始包按时间戳稳定合并，
    原始包的顺序/时间戳/方向都不变。密度以原始包数为基准；窗口（5000）填满时，
    被挤到窗口外的尾部包会被报告为 dropped_tail。
    """

    name = "inject"
    label = "虚拟包注入"
    desc = "在原始包之间插入伪造包：时间戳在原始跨度内随机、方向随机 ±1，原始包保持不变。密度以原始包数为基准，最高 100%。窗口填满时尾部原始包会被挤出。"
    params = (Param("density", "注入密度", "int", 20, 0, 100, 5, "%", neutral=0),)

    def apply(
        self, x: np.ndarray, rng: np.random.Generator, p: dict[str, Any]
    ) -> tuple[np.ndarray, dict[str, Any]]:
        n = active_length(x)
        out = np.zeros_like(x)
        budget = int(x.shape[0])
        density = int(p["density"])
        info: dict[str, Any] = {"density": density, "added": 0, "total_before": n}

        if n == 0 or density <= 0:
            out[:n] = x[:n]
            info["total_after"] = n
            return out, info

        wanted = int(round(n * density / 100.0))
        k = max(0, min(wanted, n))
        if k == 0:
            out[:n] = x[:n]
            info["total_after"] = n
            return out, info

        seg = x[:n].astype(np.float64)
        mag = np.abs(seg)
        fake_t = np.sort(rng.uniform(float(mag[0]), float(mag[-1]), k))
        fake_d = rng.choice(np.array([-1.0, 1.0]), size=k)

        times = np.concatenate([mag, fake_t])
        dirs = np.concatenate([np.sign(seg), fake_d])
        order = np.argsort(times, kind="stable")  # 时间戳相同则原始包在前
        times, dirs = times[order], dirs[order]

        dropped = max(0, times.size - budget)
        if dropped:
            times, dirs = times[:budget], dirs[:budget]

        merged = (dirs * times).astype(x.dtype)
        out[: merged.size] = merged

        info.update({"added": k, "total_after": int(merged.size), "dropped_tail": dropped})
        if dropped:
            info["note"] = (
                f"窗口只有 {budget} 个槽位，注入 {k} 个虚拟包后尾部 {dropped} 个原始包被挤出"
            )
        return out, info
