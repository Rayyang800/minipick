"""步驟 2：SAM2 全圖自動分割(32×32 個點當 prompt)，再濾掉明顯不是物體的 mask。

濾掉的三種：
- 反光光斑：小 mask 裡一半以上的像素接近死白
- 背景：貼著畫面 3 條以上的邊
- AprilTag 標籤紙：40% 以上落在 tag(含白邊)範圍
其他(桌面、手臂、地板…)留給空間分析用 3D 規則剔除。
"""
from __future__ import annotations

import cv2
import numpy as np

from .. import config
from . import models


def resize_for_sam2(image, max_side=config.SAM2_MAX_SIDE):
    h, w = image.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s >= 1.0:
        return image, 1.0
    return cv2.resize(image, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA), s


def upsize(mask, hw):
    return cv2.resize(mask.astype(np.uint8), (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST) > 0


def is_glare(mask, v_channel):
    if mask.mean() > 0.08:
        return False
    v = v_channel[mask]
    return len(v) > 0 and (v > 240).mean() > 0.5


def is_background(mask):
    H, W = mask.shape
    border = mask[0].sum() + mask[-1].sum() + mask[:, 0].sum() + mask[:, -1].sum()
    edges = sum([mask[0].any(), mask[-1].any(), mask[:, 0].any(), mask[:, -1].any()])
    return border / (2 * H + 2 * W) > 0.3 and edges >= 3


def tag_paper_region(shape, tag_corners, pad=2.0):
    if tag_corners is None:
        return None
    c = tag_corners.mean(0)
    poly = (c + pad * (tag_corners - c)).astype(np.int32)
    m = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(m, poly, 1)
    return m > 0


def segment_auto(image_rgb, tag_corners=None, log=print):
    """回傳 [{'mask': bool(H,W), 'score': float, 'source': 'sam2_auto'}]。"""
    import torch
    H, W = image_rgb.shape[:2]
    small, s = resize_for_sam2(image_rgb)
    with torch.inference_mode():
        anns = models.sam2_auto().generate(small)
    v = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)[:, :, 2]
    tag = tag_paper_region((H, W), tag_corners)
    out, n_rej = [], {"glare": 0, "background": 0, "tag": 0}
    area_small = small.shape[0] * small.shape[1]
    for a in sorted(anns, key=lambda x: -x["area"]):
        frac = a["area"] / area_small
        if frac < config.MIN_MASK_FRAC or frac > config.MAX_MASK_FRAC:
            continue
        m = a["segmentation"].astype(bool)
        if s < 1.0:
            m = upsize(m, (H, W))
        if is_glare(m, v):
            n_rej["glare"] += 1
            continue
        if is_background(m):
            n_rej["background"] += 1
            continue
        if tag is not None and (m & tag).sum() / max(m.sum(), 1) > 0.4:
            n_rej["tag"] += 1
            continue
        out.append({"mask": m, "score": float(a.get("predicted_iou", 0.0)), "source": "sam2_auto"})
    log(f"[SAM2] {len(anns)} 個候選 → 留 {len(out)} 個(濾掉 反光 {n_rej['glare']}、背景 {n_rej['background']}、tag {n_rej['tag']})")
    return out


def mask_bbox(m):
    ys, xs = np.nonzero(m)
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None
