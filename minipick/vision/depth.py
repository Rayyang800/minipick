"""步驟 3：Depth Anything V2(相對深度) → 公尺深度。

模型輸出的是「類視差」(越大越近)，沒有尺度。我們知道三件事：
1. 桌面 tag(8cm)的 3D 位置 → tag 範圍內每個像素的真實深度
2. 桌面 = tag 平面 → 只要一個像素是桌面，它的真實深度可以用「視線打到平面」直接算
3. 拍照當下的手臂姿態(FK) → 手臂表面點的真實深度(這是唯一有「高度」的錨點)

模型：1/Z = a·rel + b + c·u + e·v   (u, v 是正規化的像素座標，c、e 吸收斜拍造成的低頻誤差)
反覆擬合：每輪只留下離 tag 平面 ±8mm 的像素當桌面(物體在上面、地板在下面，會自動被排除)。
"""
from __future__ import annotations

import numpy as np

from .. import config
from . import models


def relative_depth(image_rgb):
    import cv2
    from PIL import Image
    rel = models.depth_pipe()(Image.fromarray(image_rgb))["predicted_depth"]
    rel = rel.squeeze().detach().cpu().numpy().astype(np.float32)
    H, W = image_rgb.shape[:2]
    if rel.shape != (H, W):
        rel = cv2.resize(rel, (W, H), interpolation=cv2.INTER_LINEAR)
    return rel


def tag_anchors(tag_R, tag_t, corners_px, K, grid_n=12):
    """tag 四角 + tag 範圍內一格點的(像素, 真實深度)。"""
    import cv2
    s = config.TABLE_TAG_SIZE_M / 2
    c3 = np.array([[-s, -s, 0], [s, -s, 0], [s, s, 0], [-s, s, 0]], float) @ tag_R.T + tag_t
    pix, z = [corners_px], [c3[:, 2]]
    n = tag_R[:, 2]
    d = -n @ tag_t
    lo, hi = corners_px.min(0), corners_px.max(0)
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], grid_n), np.linspace(lo[1], hi[1], grid_n))
    g = np.stack([gx.ravel(), gy.ravel()], 1)
    cont = corners_px.astype(np.float32).reshape(-1, 1, 2)
    g = g[[cv2.pointPolygonTest(cont, (float(x), float(y)), False) >= 0 for x, y in g]]
    rays = np.stack([(g[:, 0] - K["cx"]) / K["fx"], (g[:, 1] - K["cy"]) / K["fy"], np.ones(len(g))], 1)
    lam = -d / (rays @ n)
    pix.append(g)
    z.append(lam)
    return np.vstack(pix), np.concatenate(z)


def fit_metric(rel, tag_R, tag_t, corners_px, K, arm_px=None, arm_z=None, grid_step=8, n_iter=8):
    """回傳 (公尺深度 float32 (H,W), info dict)。"""
    H, W = rel.shape
    fx, fy, cx, cy = K["fx"], K["fy"], K["cx"], K["cy"]
    n = np.asarray(tag_R)[:, 2]
    d = -float(n @ tag_t)
    a_px, a_z = tag_anchors(tag_R, tag_t, corners_px, K)

    def sample(px):
        u = np.clip(px[:, 0].astype(int), 0, W - 1)
        v = np.clip(px[:, 1].astype(int), 0, H - 1)
        return rel[v, u].astype(np.float64), (px[:, 0] - W / 2) / W, (px[:, 1] - H / 2) / H

    ar, aun, avn = sample(a_px)
    a, b = np.linalg.lstsq(np.stack([ar, np.ones_like(ar)], 1), 1 / a_z, rcond=None)[0]
    c = e = 0.0

    gv, gu = np.mgrid[0:H:grid_step, 0:W:grid_step]
    u, v = gu.ravel().astype(float), gv.ravel().astype(float)
    rays = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], 1)
    den = rays @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        z_plane = -d / den
    valid = (np.abs(den) > 1e-8) & (z_plane > 0) & np.isfinite(z_plane)
    r = rel[v.astype(int), u.astype(int)].astype(float)
    un, vn = (u - W / 2) / W, (v - H / 2) / H

    def height(Z):     # 離 tag 平面的高度，正 = 相機那一側
        P = np.stack([(u - cx) * Z / fx, (v - cy) * Z / fy, Z], 1)
        sd = P @ n + d
        return -sd if d < 0 else sd

    tag_w = np.sqrt(20.0)
    have_arm = arm_px is not None and len(arm_px) >= 30
    if have_arm:
        er, eun, evn = sample(arm_px)
        ez = np.asarray(arm_z, float)
        e_ok = np.isfinite(er) & (ez > 0)
        ew = np.sqrt(max(valid.sum(), 1) / max(e_ok.sum(), 1))
    inl = valid
    for it in range(n_iter):
        Z = 1 / np.maximum(a * r + b + c * un + e * vn, 1e-6)
        inl = valid & (np.abs(height(Z)) < (0.03 if it < 2 else config.TABLE_INLIER_M))
        if inl.sum() < 50:
            break
        if have_arm and it >= 1:
            if it >= 2:     # 剔除被擋住 / 邊緣糊掉的手臂點
                res = 1 / np.maximum(a * er + b + c * eun + e * evn, 1e-6) - ez
                med = np.median(res[e_ok])
                mad = np.median(np.abs(res[e_ok] - med)) * 1.4826 + 1e-4
                e_ok &= np.abs(res - med) < max(3 * mad, 0.01)
            A = np.vstack([np.stack([r[inl], np.ones(inl.sum()), un[inl], vn[inl]], 1),
                           np.stack([ar, np.ones_like(ar), aun, avn], 1) * tag_w,
                           np.stack([er[e_ok], np.ones(e_ok.sum()), eun[e_ok], evn[e_ok]], 1) * ew])
            y = np.concatenate([1 / z_plane[inl], tag_w / a_z, ew / ez[e_ok]])
            a, b, c, e = np.linalg.lstsq(A, y, rcond=None)[0]
        else:       # 沒有手臂錨點：a 由 tag 固定，只解 b、c、e
            A = np.vstack([np.stack([np.ones(inl.sum()), un[inl], vn[inl]], 1),
                           np.stack([np.ones_like(ar), aun, avn], 1) * tag_w])
            y = np.concatenate([1 / z_plane[inl] - a * r[inl], (1 / a_z - a * ar) * tag_w])
            b, c, e = np.linalg.lstsq(A, y, rcond=None)[0]

    vv, uu = np.mgrid[0:H, 0:W]
    inv = a * rel + b + c * (uu - W / 2) / W + e * (vv - H / 2) / H
    metric = np.clip(1 / np.maximum(inv, 1e-6), 0, 10).astype(np.float32)
    z_tag = 1 / np.maximum(a * ar + b + c * aun + e * avn, 1e-6)
    info = {"params": [float(a), float(b), float(c), float(e)],
            "table_inlier_frac": float(inl[valid].mean()) if valid.any() else 0.0,
            "tag_rmse_m": float(np.sqrt(np.mean((z_tag - a_z) ** 2))),
            "arm_anchors_used": int(e_ok.sum()) if have_arm else 0}
    if have_arm:
        z_arm = 1 / np.maximum(a * er + b + c * eun + e * evn, 1e-6)
        info["arm_anchor_mae_m"] = float(np.mean(np.abs(z_arm[e_ok] - ez[e_ok])))
    return metric, info


def arm_anchors(arm_pts_base, tag_R, tag_t, tag_to_base, K, shape, cell=12):
    """手臂表面點(底座座標)投影到影像，z-buffer 取最前面的表面，只留內部、深度連續的格子。"""
    if arm_pts_base is None or tag_to_base is None:
        return None, None
    R_tb, t_tb = tag_to_base
    P = arm_pts_base[arm_pts_base[:, 2] - t_tb[2] < config.ARM_ANCHOR_MAX_H]
    Pc = ((P - t_tb) @ R_tb) @ tag_R.T + tag_t
    Pc = Pc[Pc[:, 2] > 0.05]
    H, W = shape
    u = K["fx"] * Pc[:, 0] / Pc[:, 2] + K["cx"]
    v = K["fy"] * Pc[:, 1] / Pc[:, 2] + K["cy"]
    gu, gv = np.floor(u / cell).astype(int), np.floor(v / cell).astype(int)
    gh, gw = H // cell, W // cell
    ok = (gu >= 0) & (gu < gw) & (gv >= 0) & (gv < gh)
    zb = np.full((gh, gw), np.inf)
    np.minimum.at(zb, (gv[ok], gu[ok]), Pc[ok, 2])
    pad = np.pad(zb, 1, constant_values=np.inf)
    nb = np.stack([pad[1 + dy:1 + dy + gh, 1 + dx:1 + dx + gw] for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    with np.errstate(invalid="ignore"):
        good = np.isfinite(zb) & np.isfinite(nb).all(0) & ((nb.max(0) - nb.min(0)) < 0.01)
    ys, xs = np.nonzero(good)
    if len(ys) < 30:
        return None, None
    return np.stack([xs * cell + cell / 2, ys * cell + cell / 2], 1).astype(float), zb[ys, xs]
