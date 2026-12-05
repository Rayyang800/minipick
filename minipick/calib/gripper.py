"""夾爪開口表：夾爪 % → 兩指之間的實際距離(公尺)。

為什麼要做：LeRobot 的夾爪 0~100% 只是馬達行程，跟兩指距離不是線性的(活動爪是旋轉的)，
規劃要知道「這個物體 5cm 寬 → 開到幾 %」。原專題量到：0%→0.5cm、25%→4.7cm、50%→8.9cm，
超過約 55% 活動爪會往後甩，所以夾取上限 55%。
做法：網頁上把夾爪開到 0 / 25 / 50%，用尺量兩指內側距離填進去。
"""
from __future__ import annotations

import time

import numpy as np

from . import store


def save_table(points):
    """points = [(pct, gap_m), ...]，至少 2 點。"""
    pts = sorted((float(p), float(g)) for p, g in points)
    if len(pts) < 2:
        raise ValueError("至少要量 2 個開口")
    g = [p[1] for p in pts]
    if any(b <= a for a, b in zip(g, g[1:])):
        raise ValueError("開口要隨 % 變大(檢查是不是量錯)")
    return store.save("gripper_gap_table.json", {"table": pts, "_comment": f"{time.strftime('%Y-%m-%d %H:%M')} 量的夾爪開口(%, 公尺)"})
