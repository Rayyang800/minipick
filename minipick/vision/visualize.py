"""把結果畫出來：標註圖(mask 填色 + pick 順序 + 疊放箭頭)、高度圖、俯視圖。"""
from __future__ import annotations

import cv2
import numpy as np

PALETTE = [(31, 80, 184), (168, 106, 44), (83, 168, 52), (5, 188, 251), (245, 92, 154), (193, 172, 0)]


def annotated(image_rgb, masks, result, roi_poly_px=None, rejected_ids=()):
    img = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR).copy()
    for rid in rejected_ids:
        if rid in masks:
            img[masks[rid]] = (img[masks[rid]] * 0.6 + np.array([120, 120, 120]) * 0.4).astype(np.uint8)
    for k, o in enumerate(result["objects"]):
        m = masks[o["id"]]
        col = np.array(PALETTE[k % len(PALETTE)], np.float32)
        img[m] = (img[m] * 0.45 + col * 0.55).astype(np.uint8)
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cs, -1, (255, 255, 255), 2)
    by_id = {o["id"]: o for o in result["objects"]}
    for e in result["stack_edges"]:
        a, b = by_id[e["above"]]["centroid_px"], by_id[e["below"]]["centroid_px"]
        cv2.arrowedLine(img, tuple(int(v) for v in a), tuple(int(v) for v in b), (40, 40, 230), 4, tipLength=0.12)
    for o in result["objects"]:
        c = tuple(int(v) for v in o["centroid_px"])
        txt = f"{o['pick_rank']}"
        cv2.circle(img, c, 22, (20, 20, 20), -1)
        cv2.circle(img, c, 22, (255, 255, 255), 2)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cv2.putText(img, txt, (c[0] - tw // 2, c[1] + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(img, f"#{o['id']} {o['height_top_m'] * 100:.1f}cm", (c[0] + 26, c[1] + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    if roi_poly_px is not None:
        cv2.polylines(img, [np.asarray(roi_poly_px, np.int32)], True, (0, 200, 255), 2)
    return img


def height_map(scene, vmax=0.08):
    h = np.clip(scene.h / vmax, 0, 1)
    img = cv2.applyColorMap((h * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[scene.h < 0.003] = (img[scene.h < 0.003] * 0.3).astype(np.uint8)
    return img


def top_view(result, reach_m=0.28, size=720, scale=1500.0):
    """俯視圖：底座在下方中間，x 往前 = 畫面往上，y 往左 = 畫面往左。"""
    img = np.full((size, size, 3), 250, np.uint8)
    to_px = lambda x, y: (int(size / 2 - y * scale), int(size - 60 - x * scale))
    for r in (0.1, 0.2, 0.3):
        cv2.circle(img, to_px(0, 0), int(r * scale), (205, 205, 205), 1)
    cv2.circle(img, to_px(0.0388, 0), int(reach_m * scale), (150, 150, 230), 1)
    cv2.circle(img, to_px(0, 0), 6, (0, 0, 0), -1)
    st = result.get("_stats", {})
    for k, o in enumerate(result["objects"]):
        if o["id"] in st:
            for x, y in st[o["id"]]["xy"][::4]:
                cv2.circle(img, to_px(x, y), 1, PALETTE[k % len(PALETTE)], -1)
    by = {o["id"]: o for o in result["objects"]}
    for e in result["stack_edges"]:
        cv2.arrowedLine(img, to_px(*by[e["above"]]["position_base_m"][:2]), to_px(*by[e["below"]]["position_base_m"][:2]),
                        (0, 0, 220), 2, tipLength=0.15)
    for o in result["objects"]:
        p = to_px(*o["position_base_m"][:2])
        cv2.putText(img, f"{o['pick_rank']}:#{o['id']}", (p[0] + 6, p[1] - 6), 0, 0.5, (0, 0, 0), 1)
    cv2.putText(img, "top view: ring = 10cm, red = 28cm vertical reach", (10, 22), 0, 0.5, (0, 0, 0), 1)
    return img
