"""夾法預覽(跟原專題 /api/grasp_preview 一樣的概念)：把每個物體「打算怎麼夾」畫回照片，不動手臂。

  洋紅色方框 = 夾取姿態時的夾爪(固定指、活動指、本體)
  黃線       = 指尖的路徑(從高處 / 安全高度直線下降到夾取點)
  紅點       = 夾取點(指尖)
  紅字       = 規劃不出來的原因
"""
from __future__ import annotations

import cv2
import numpy as np

from .calib.workflows import table_height_at
from .planner import gripper_boxes

_EDGES = [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def _to_px(scene, P):
    P = np.atleast_2d(np.asarray(P, float))
    tz = np.array([table_height_at(x, y, scene.tag_to_base) for x, y in P[:, :2]])
    return scene.project_h(P[:, :2], P[:, 2] - tz)


def _put(img, text, org, col):
    for c, w in (((0, 0, 0), 5), (col, 2)):
        cv2.putText(img, text, (int(org[0]), int(org[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.7, c, w, cv2.LINE_AA)


def render(base_img, result, plans, arm, highlight=None):
    """base_img：annotated.jpg(BGR)。plans：{id: plan}。highlight：這個 id 畫粗、其他畫淡。"""
    scene = result["_scene"]
    img = base_img.copy()
    layer = base_img.copy()
    by_id = {o["id"]: o for o in result["objects"]}
    for oid, p in plans.items():
        o = by_id.get(oid)
        if o is None:
            continue
        strong = highlight is None or oid == highlight
        dst = img if strong else layer
        if not p.get("ok"):
            c = o.get("centroid_px", [0, 0])
            _put(dst, f"#{oid} X", (c[0] + 12, c[1] + 28), (60, 60, 255))     # 原因在記錄裡(cv2 畫不出中文)
            continue
        qs = [np.asarray(q) for q in (p.get("pre_descent") or []) + p["descent"]]
        tips = _to_px(scene, np.array([arm.fingertip(q) for q in qs])).astype(np.int32)
        cv2.polylines(dst, [tips], False, (0, 230, 255), 3 if strong else 2, cv2.LINE_AA)
        T = arm.fk(np.asarray(p["q_grasp"]))
        for lo, hi in gripper_boxes(p["opening_m"]).values():
            c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            uv = _to_px(scene, c @ T[:3, :3].T + T[:3, 3]).astype(np.int32)
            for a, b in _EDGES:
                cv2.line(dst, tuple(uv[a]), tuple(uv[b]), (255, 60, 220), 3 if strong else 2, cv2.LINE_AA)
        cv2.circle(dst, tuple(tips[-1]), 7, (0, 0, 255), -1)
        if strong:
            _put(dst, f"#{oid} open {p['opening_m'] * 100:.1f}cm  tip {p['tip_above_table_m'] * 100:.1f}cm",
                 (tips[-1][0] + 12, tips[-1][1] - 12), (255, 60, 220))
    if highlight is not None:
        img = cv2.addWeighted(img, 0.7, layer, 0.3, 0)     # 其他物體的規劃畫淡一點
    return img
