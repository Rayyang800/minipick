"""步驟 3b：用高度圖把 SAM2 漏掉的物體找回來。

SAM2 自動模式在畫面上撒 32×32 個點；斜拍時細長的小東西(螢光筆約 40px 寬)會剛好落在點跟點之間。
但它在高度圖上是一塊明顯的凸起。做法：
  1. top-hat：高度 - 附近(約 15cm)桌面高度的中位數 → 只留「相對附近凸起」(單眼深度遠處桌面會翹起來)
  2. 凸起 > 5mm / 2.5cm / 5cm 三個門檻、在桌上(視線打到桌面平面 60cm 內)、沒被既有 mask 蓋到、不是手臂
  3. 每個連通區塊裡撒密一點的點(間距 ~ 區塊最粗處半寬)各自 prompt SAM2，
     候選分數 = SAM2 分數 × 落在區塊裡的比例 × 凸度² × √面積，由高到低挑互不重疊的
  4. 同一直線上的兩段碎片(被上面的東西切斷)合成一個
"""
from __future__ import annotations

import cv2
import numpy as np

from . import models
from .segment import resize_for_sam2, upsize

RAISED_LEVELS_M = (0.005, 0.025, 0.05)
MAX_RAISED_M, MAX_XY_M = 0.30, 0.60
BIG_MASK_FRAC = 0.05
MIN_BLOB_PX_AT_50CM = 900
MAX_PROPOSALS = 12
NEAR_REACH_M = 0.40          # 離底座這麼近的凸起優先補分割(遠處背景的大凸起不要搶掉名額)
DENSE_MAX_POINTS = 48


def solidity(m):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return 0.0
    return float(min(1.0, m.sum() / max(cv2.contourArea(cv2.convexHull(np.vstack(cs))), 1.0)))


def _axis(m):
    ys, xs = np.nonzero(m)
    P = np.stack([xs, ys], 1).astype(float)
    c = P.mean(0)
    w, v = np.linalg.eigh(np.cov((P - c).T))
    return c, v[:, 1], np.sqrt(w[1] / max(w[0], 1e-6))


def merge_collinear(found):
    out, merged = list(found), True
    while merged:
        merged = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                ci, ai, ei = _axis(out[i])
                cj, aj, ej = _axis(out[j])
                if min(ei, ej) < 2.0 or abs(ai @ aj) < np.cos(np.radians(15)):
                    continue
                width = 0.5 * np.sqrt(out[i].sum() / max(ei, 1)) + 0.5 * np.sqrt(out[j].sum() / max(ej, 1))
                if abs((cj - ci) @ np.array([-ai[1], ai[0]])) > 0.6 * width:
                    continue
                out[i] = out[i] | out[j]
                del out[j]
                merged = True
                break
            if merged:
                break
    return out


def find_blobs(scene, existing_masks, arm=None):
    K, depth, H, W = scene.K, scene.depth, scene.H, scene.W
    covered = np.zeros((H, W), bool)
    for m in existing_masks:
        if m.mean() < BIG_MASK_FRAC:
            covered |= m
    covered = cv2.dilate(covered.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    # top-hat：相對附近桌面的高度
    ds = 4
    hs = cv2.resize(scene.h, (W // ds, H // ds), interpolation=cv2.INTER_AREA)
    h_u8 = np.clip(hs * 1000 + 50, 0, 255).astype(np.uint8)
    k = int(0.15 * K["fx"] / ds / max(float(np.median(depth[depth > 0])), 0.1)) | 1
    local = (cv2.medianBlur(h_u8, min(k, 255)).astype(np.float32) - 50) / 1000
    h_rel = scene.h - cv2.resize(local, (W, H), interpolation=cv2.INTER_LINEAR)
    # 在桌上：視線打到桌面平面的位置離底座 60cm 內(背景的深度不可靠，不用深度判斷)
    vv, uu = np.mgrid[0:H, 0:W]
    rays = np.stack([(uu - K["cx"]) / K["fx"], (vv - K["cy"]) / K["fy"], np.ones((H, W))], -1)
    n_c = scene.R_ct[:, 2]
    d_c = -float(n_c @ scene.t_ct)
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = -d_c / (rays @ n_c)
    hit_tag = (rays * lam[..., None] - scene.t_ct) @ scene.R_ct
    R_tb, t_tb = scene.tag_to_base
    hit_xy = (hit_tag @ R_tb.T + t_tb)[..., :2]
    ok = (lam > 0) & (np.hypot(hit_xy[..., 0], hit_xy[..., 1]) < MAX_XY_M) & (scene.h < MAX_RAISED_M) & ~covered
    if arm is not None:
        ok &= ~(cv2.dilate(arm.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
    blobs = []
    for level in RAISED_LEVELS_M:
        rz = cv2.morphologyEx(((h_rel > level) & ok).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(rz, 8)
        for i in range(1, n):
            comp = lab == i
            z = float(np.median(depth[comp]))
            if st[i, cv2.CC_STAT_AREA] < MIN_BLOB_PX_AT_50CM * (0.5 / max(z, 0.1)) ** 2:
                continue
            x0, y0, wb, hb = st[i, :4]
            if x0 <= 3 or y0 <= 3 or x0 + wb >= W - 3 or y0 + hb >= H - 3:
                continue
            if any((comp & b).sum() > 0.8 * max(comp.sum(), b.sum()) for _, _, b in blobs):
                continue
            reach = float(np.hypot(*np.median(hit_xy[comp], 0)))
            blobs.append((reach > NEAR_REACH_M, int(st[i, cv2.CC_STAT_AREA]), comp))
    # 手臂搆得到的先(同一組裡大的先)：以前只照面積排，桌上被壓住、露出一小角的盒子會被背景擠掉
    blobs.sort(key=lambda b: (b[0], -b[1]))
    return [b for _, _, b in blobs[:MAX_PROPOSALS]], h_rel


def dense_masks(pred, sc, H, W, comp, taken_masks):
    import torch
    Hs, Ws = int(round(H * sc)), int(round(W * sc))
    small = lambda m: cv2.resize(m.astype(np.uint8), (Ws, Hs), interpolation=cv2.INTER_NEAREST) > 0
    comp_d = cv2.dilate(comp.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    comp_s, comp_ds = small(comp), small(comp_d)
    taken = np.zeros((Hs, Ws), bool)
    for m0 in taken_masks:
        taken |= small(m0)
    region = comp_s & ~(cv2.dilate(taken.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    dt = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 5)
    if dt.max() < 2:
        return []
    step = max(6, int(dt.max()))
    yy, xx = np.mgrid[0:Hs:step, 0:Ws:step]
    sel = region[yy, xx] & (dt[yy, xx] >= 0.4 * dt.max())
    pts = np.stack([xx[sel], yy[sel]], 1).astype(float)
    if len(pts) == 0:
        return []
    if len(pts) > DENSE_MAX_POINTS:
        pts = pts[np.linspace(0, len(pts) - 1, DENSE_MAX_POINTS).astype(int)]
    with torch.inference_mode():
        ms, scores, _ = pred.predict(point_coords=pts[:, None, :], point_labels=np.ones((len(pts), 1)),
                                     multimask_output=True)
    ms, scores = np.asarray(ms).reshape(-1, Hs, Ws) > 0, np.asarray(scores).reshape(-1)
    cands = []
    for m, s in zip(ms, scores):
        a = int(m.sum())
        if a < 300 * sc * sc or a > BIG_MASK_FRAC * Hs * Ws:
            continue
        prec = (m & comp_ds).sum() / a
        if prec < 0.6 or (m & taken).sum() > 0.3 * a:
            continue
        cands.append((float(s) * prec * solidity(m) ** 2 * np.sqrt(a), float(s), m))
    cands.sort(key=lambda c: -c[0])
    chosen = []
    for q, s, m in cands:
        if s < 0.5 or any((m & c).sum() > 0.3 * min(m.sum(), c.sum()) for c in chosen):
            continue
        chosen.append(m)
    return [upsize(m, (H, W)) if sc < 1.0 else m for m in merge_collinear(chosen)]


def propose(image_rgb, scene, existing_masks, arm=None, log=print):
    blobs, h_rel = find_blobs(scene, existing_masks, arm)
    if not blobs:
        log("[3b] 高度圖上沒有漏掉的凸起")
        return []
    log(f"[3b] {len(blobs)} 塊凸起沒被分割到，用密集點 prompt 補分割")
    import torch
    small, sc = resize_for_sam2(image_rgb)
    pred = models.sam2_predictor()
    with torch.inference_mode():
        pred.set_image(small)
    added = []
    for comp in blobs:
        for m in dense_masks(pred, sc, scene.H, scene.W, comp, added):
            if any((m & m0).sum() > 0.5 * min(m.sum(), m0.sum()) for m0 in added):
                continue
            added.append(m)
            log(f"  補上一塊：高 {np.percentile(h_rel[m], 90) * 100:.1f}cm，{int(m.sum())} px")
    return [{"mask": m, "score": 1.0, "source": "height_proposal"} for m in added]
