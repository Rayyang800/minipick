"""步驟 4：空間分析 —— 在「手臂底座座標」裡判斷哪些是物體、誰壓在誰上面、先拿哪個。

斜拍時「前面的東西在照片上擋住後面的東西」只是遮擋，不是疊放；所以全部改在 3D 做：
  4a 剔除：桌面以下 / 平的 / 太大 / 太遠 / 太高 / 底座旁 / 手臂本體 / 周圍不是桌面
  4b 去重複：SAM2 會同時給「整個物體」跟「物體的一個面」
  4c 疊放證據(三種，任一成立)：
       contact  上面物體朝相機那側的下緣，3D 上緊貼著下面物體的表面，而且離桌面有高度
       overlap  俯視範圍重疊，重疊處照片上看到的是誰、表面比另一個的頂還高 → 它在上面
       split    矮的 B 被 A 切成兩段，兩段中間的空隙大多被 A 蓋住 → A 在 B 上
  4d pick order：拓撲排序(上面的先)；緊貼時先拿高的；其餘離底座近的先
"""
from __future__ import annotations

import cv2
import numpy as np

from .. import config

# 剔除
BELOW_TABLE_M, BOTTOM_BELOW_M = -0.015, -0.012
FLAT_FRAC = 0.70
THIN_KEEP_MAX_M, THIN_KEEP_MAX_AREA, THIN_MIN_TOP_M = 0.20, 0.01, 0.002
TOO_HIGH_M = 0.40
ARM_OVERLAP_FRAC = 0.40
SUPPORT_RING_M, SUPPORT_RING_MAX_AREA, SUPPORT_RING_MIN = 0.015, 0.003, 0.28
# 去重複
CONTAIN_FRAC, SAME_OBJECT_DH_M = 0.85, 0.015
# 接觸
CONTACT_SEARCH_M, CONTACT_INSET_PX = 0.02, 5
CONTACT_MAX_DIST_M, CONTACT_MAX_DH_M, CONTACT_MIN_H_M = 0.025, 0.012, 0.008
CONTACT_MIN_PX = 12
TABLE_CONTACT_MAX_H_M = 0.008
# 重疊
OCCLUDED_EXT_M, LIFTED_DH_M = 0.04, 0.008
# 切兩段
SPLIT_MAX_TOP_M, SPLIT_MIN_GAP_FRAC = 0.06, 0.5
# 同一個物體被上面的東西擋成兩段、SAM2 切成兩個 mask：兩段頂部高度差、跟連線的橫向偏移(÷ 合起來的寬)上限
HALVES_MAX_DTOP_M, HALVES_MAX_OFFSET = 0.015, 0.5
HALVES_MAX_WIDTH_RATIO, HALVES_MAX_WIDTH_GROW = 1.5, 1.3   # 兩段橫向寬度比、合起來最多比較寬的那段寬多少
# 排序
NEAR_HIGHER_DIST_M, NEAR_HIGHER_DTOP_M = 0.03, 0.005
FLAT_TILT_DEG, EDGE_TILT_DEG = 20.0, 60.0


class Scene:
    """每個像素的底座座標 (x, y) 與離桌面高度 h(桌面 = tag 平面)。"""

    def __init__(self, depth, K, cam_to_tag, tag_to_base):
        self.K, self.depth = K, depth
        self.H, self.W = depth.shape
        v, u = np.mgrid[0:self.H, 0:self.W]
        Pc = np.stack([(u - K["cx"]) * depth / K["fx"], (v - K["cy"]) * depth / K["fy"], depth], -1)
        self.R_ct, self.t_ct = cam_to_tag
        cam_in_tag = -self.R_ct.T @ self.t_ct
        self.up = 1.0 if cam_in_tag[2] > 0 else -1.0       # tag z 軸指進桌面 → up = -1
        Pt = (Pc - self.t_ct) @ self.R_ct
        self.h = (Pt[..., 2] * self.up).astype(np.float32)
        self.tag_to_base = tag_to_base
        R_tb, t_tb = tag_to_base
        self.xy = (Pt @ R_tb.T + t_tb)[..., :2].astype(np.float32)
        self.cam_xy = (R_tb @ cam_in_tag + t_tb)[:2]

    def project_h(self, xy, h):
        """底座 (x, y) + 離桌面高度 h → 像素。"""
        xy = np.atleast_2d(xy)
        zt = (np.full(len(xy), float(h)) if np.ndim(h) == 0 else np.asarray(h, float)) * self.up
        R_tb, t_tb = self.tag_to_base
        xyt = np.linalg.solve(R_tb[:2, :2], (xy - t_tb[:2] - np.outer(zt, R_tb[:2, 2])).T).T
        Pc = np.column_stack([xyt, zt]) @ self.R_ct.T + self.t_ct
        z = np.maximum(Pc[:, 2], 1e-6)
        return np.stack([self.K["fx"] * Pc[:, 0] / z + self.K["cx"], self.K["fy"] * Pc[:, 1] / z + self.K["cy"]], 1)

    def project_base(self, P):
        R_tb, t_tb = self.tag_to_base
        Pc = ((np.atleast_2d(P) - t_tb) @ R_tb) @ self.R_ct.T + self.t_ct
        z = np.maximum(Pc[:, 2], 1e-6)
        return np.stack([self.K["fx"] * Pc[:, 0] / z + self.K["cx"], self.K["fy"] * Pc[:, 1] / z + self.K["cy"]], 1), Pc[:, 2]

    def toward_camera_dir(self, px):
        """影像上 px 這點「沿桌面往相機靠近」的像素方向(斜拍時大約是往下)。"""
        x, y = int(np.clip(px[0], 0, self.W - 1)), int(np.clip(px[1], 0, self.H - 1))
        p0 = self.xy[y, x].astype(float)
        d = self.cam_xy - p0
        d /= np.linalg.norm(d) + 1e-9
        q = self.project_h(np.stack([p0, p0 + d * 0.02]), max(float(self.h[y, x]), 0.0))
        w = q[1] - q[0]
        return w / (np.linalg.norm(w) + 1e-9)


def arm_mask(scene, arm_pts_base, dilate_px=9):
    """手臂表面點投影 → 手臂在照片上的輪廓。"""
    if arm_pts_base is None:
        return None
    q, z = scene.project_base(arm_pts_base)
    ok = (z > 0.05) & (q[:, 0] >= 0) & (q[:, 0] < scene.W) & (q[:, 1] >= 0) & (q[:, 1] < scene.H)
    out = np.zeros((scene.H, scene.W), np.uint8)
    for (u, v), zz in zip(q[ok], z[ok]):
        cv2.circle(out, (int(u), int(v)), max(3, int(0.012 * scene.K["fx"] / zz)), 1, -1)
    return cv2.dilate(out, np.ones((dilate_px, dilate_px), np.uint8)) > 0


def mask_stats(scene, mask):
    m = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if m.sum() < 50:
        m = mask
    ys, xs = np.nonzero(m)
    if len(xs) > 30000:
        sel = np.random.default_rng(0).choice(len(xs), 30000, replace=False)
        ys, xs = ys[sel], xs[sel]
    h, xy = scene.h[ys, xs], scene.xy[ys, xs]
    ok = np.isfinite(h) & np.isfinite(xy).all(1) & (scene.depth[ys, xs] > 0)
    return {"ys": ys[ok], "xs": xs[ok], "h": h[ok], "xy": xy[ok]}


def reject_reason(st, area_frac, arm_overlap):
    h, xy = st["h"], st["xy"]
    if len(h) < 30:
        return "有效 3D 點太少"
    h50, h90, h5 = np.median(h), np.percentile(h, 90), np.percentile(h, 5)
    if arm_overlap is not None and arm_overlap > ARM_OVERLAP_FRAC:
        return f"手臂本體(重疊 {arm_overlap * 100:.0f}%)"
    if h50 < BELOW_TABLE_M:
        return f"桌面以下(中位高度 {h50 * 100:.1f}cm)"
    if h5 < BOTTOM_BELOW_M:
        return f"伸到桌面以下(底部 {h5 * 100:.1f}cm)"
    if h50 > TOO_HIGH_M:
        return f"太高({h50 * 100:.0f}cm)"
    cx, cy = np.median(xy, 0)
    r = float(np.hypot(cx, cy))
    if r > config.MAX_DIST_FROM_BASE_M:
        return f"太遠({r * 100:.0f}cm)"
    if r < config.MIN_DIST_FROM_BASE_M or cx < 0:
        return f"在底座旁/後面(x={cx * 100:.0f} y={cy * 100:.0f}cm)"
    (_, _), (w, l), _ = cv2.minAreaRect(xy.astype(np.float32) * 1000)
    long_m = max(w, l) / 1000
    # 單眼深度會把細的東西壓扁(筆只估出 3~8mm 高)：小塊、有一點高度的不套「平的」規則
    thin_ok = long_m <= THIN_KEEP_MAX_M and area_frac <= THIN_KEEP_MAX_AREA and h90 >= THIN_MIN_TOP_M
    if h90 < config.FLAT_TOP_M and not thin_ok:
        return f"平的(頂部 {h90 * 1000:.0f}mm)"
    flat = float(np.mean(np.abs(h) < 0.008))
    if flat > FLAT_FRAC and not thin_ok:
        return f"大部分貼著桌面({flat * 100:.0f}%)"
    if long_m > config.MAX_FOOTPRINT_M:
        return f"太大(俯視長邊 {long_m * 100:.0f}cm)"
    return None


def dedupe(ids, masks, stats, scores):
    dropped = {}
    order = sorted(ids, key=lambda i: masks[i].sum())
    for k, s in enumerate(order):
        if s in dropped:
            continue
        for b in order[k + 1:]:
            if b in dropped:
                continue
            if (masks[s] & masks[b]).sum() < CONTAIN_FRAC * masks[s].sum():
                continue
            rest = masks[b] & ~masks[s]
            if rest.sum() < 0.15 * masks[b].sum():
                lose = s if scores[s] <= scores[b] else b
                dropped[lose] = f"跟 #{b if lose == s else s} 幾乎同一塊"
                if lose == s:
                    break
                continue
            sb = stats[b]
            outside = ~masks[s][sb["ys"], sb["xs"]]
            h_rest = float(np.median(sb["h"][outside])) if outside.any() else np.median(stats[s]["h"])
            if abs(np.median(stats[s]["h"]) - h_rest) <= SAME_OBJECT_DH_M:
                dropped[s] = f"是 #{b} 的一部分"
                break
            dropped[b] = f"是好幾個東西的聯集(含 #{s})"
    return [i for i in ids if i not in dropped], dropped


def find_contacts(scene, masks, ids, union):
    """證據 1：接觸。回傳 (support {(上,下): 像素數}, table_contact {id: 像素數}, contact_px)。"""
    support, contact_px, table_contact = {}, {}, {}
    owner = np.zeros((scene.H, scene.W), np.int32)
    for i in ids:
        owner[masks[i]] = i
    for a in ids:
        ma = masks[a].astype(np.uint8)
        ys, xs = np.nonzero((ma - cv2.erode(ma, np.ones((3, 3), np.uint8))) > 0)
        if len(xs) == 0:
            continue
        if len(xs) > 4000:
            sel = np.linspace(0, len(xs) - 1, 4000).astype(int)
            ys, xs = ys[sel], xs[sel]
        cy, cx = np.nonzero(masks[a])
        d = scene.toward_camera_dir((cx.mean(), cy.mean()))
        z_med = float(np.median(scene.depth[masks[a]]))
        search = int(np.ceil(CONTACT_SEARCH_M * scene.K["fx"] / max(z_med, 0.05)))
        pin_u = np.clip(np.round(xs - d[0] * CONTACT_INSET_PX).astype(int), 0, scene.W - 1)
        pin_v = np.clip(np.round(ys - d[1] * CONTACT_INSET_PX).astype(int), 0, scene.H - 1)
        inside = masks[a][pin_v, pin_u]
        PA = np.concatenate([scene.xy[pin_v, pin_u], scene.h[pin_v, pin_u, None]], 1)
        found = np.zeros(len(xs), bool)
        path_min_h = np.full(len(xs), np.inf)
        for k in range(2, search + 1):
            qu = np.clip(np.round(xs + d[0] * k).astype(int), 0, scene.W - 1)
            qv = np.clip(np.round(ys + d[1] * k).astype(int), 0, scene.H - 1)
            other = owner[qv, qu]
            hit = ~found & inside & (other != a) & ~masks[a][qv, qu]
            free = (other == 0) & ~masks[a][qv, qu]
            path_min_h = np.where(free & ~found, np.minimum(path_min_h, scene.h[qv, qu]), path_min_h)
            if not hit.any():
                continue
            ou = np.clip(np.round(xs + d[0] * (k + CONTACT_INSET_PX)).astype(int), 0, scene.W - 1)
            ov = np.clip(np.round(ys + d[1] * (k + CONTACT_INSET_PX)).astype(int), 0, scene.H - 1)
            PB = np.concatenate([scene.xy[ov, ou], scene.h[ov, ou, None]], 1)
            dist = np.linalg.norm(PA - PB, axis=1)
            dh = np.abs(PA[:, 2] - PB[:, 2])
            for idx in np.nonzero(hit)[0]:
                found[idx] = True
                b = int(other[idx])
                if b == 0 and not union[qv[idx], qu[idx]]:
                    if scene.h[qv[idx], qu[idx]] > TABLE_CONTACT_MAX_H_M:
                        found[idx] = False          # 縫裡的暗邊，繼續往外找
                        continue
                    if PA[idx, 2] < TABLE_CONTACT_MAX_H_M and dist[idx] < CONTACT_MAX_DIST_M:
                        table_contact[a] = table_contact.get(a, 0) + 1
                    continue
                if b == 0 or b not in ids:
                    continue
                if (dist[idx] < CONTACT_MAX_DIST_M and dh[idx] < CONTACT_MAX_DH_M and PA[idx, 2] > CONTACT_MIN_H_M
                        and PB[idx, 2] > CONTACT_MIN_H_M and path_min_h[idx] > CONTACT_MIN_H_M):
                    support[(a, b)] = support.get((a, b), 0) + 1
                    contact_px.setdefault((a, b), []).append((float(xs[idx]), float(ys[idx])))
    return support, table_contact, {k: np.mean(v, 0).tolist() for k, v in contact_px.items()}


def overlap_stacking(scene, masks, ids, stats, table_contact):
    """證據 2：俯視重疊。每個物體的俯視範圍 = 看得到的 + 被別人擋住、離看得到的 4cm 內的(柱體投影)。
    兩個範圍重疊處，照片上看到誰、而且表面比另一個的頂還高 → 它在上面。"""
    if sum(1 for i in ids if len(stats[i]["xy"])) < 2:
        return []
    H, W, cell = scene.H, scene.W, config.OVERLAP_CELL_M
    dil = {i: cv2.dilate(masks[i].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0 for i in ids}
    allxy = np.vstack([stats[i]["xy"] for i in ids if len(stats[i]["xy"])])
    lo, hi = allxy.min(0) - 0.05, allxy.max(0) + 0.05
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], cell), np.arange(lo[1], hi[1], cell))
    G, shape = np.stack([gx.ravel(), gy.ravel()], 1), gx.shape

    def in_mask(m, uv):
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        out = np.zeros(len(uv), bool)
        out[ok] = m[v[ok], u[ok]]
        return out

    tops = {i: max(0.005, float(np.percentile(stats[i]["h"], 95))) for i in ids}
    uv_base = scene.project_h(G, 0.003)
    V, E = {}, {}
    r = int(np.ceil(OCCLUDED_EXT_M / cell))
    for i in ids:
        others = np.zeros((H, W), bool)
        for k in ids:
            if k != i:
                others |= dil[k]
        uv_top = scene.project_h(G, tops[i])
        vb, vt = in_mask(dil[i], uv_base), in_mask(dil[i], uv_top)
        ob, ot = in_mask(others, uv_base), in_mask(others, uv_top)
        V[i] = vb & vt
        near = cv2.dilate(V[i].reshape(shape).astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).ravel() > 0
        E[i] = ((vb | ob) & (vt | ot)) & (ob | ot) & ~V[i] & near
    adj = {i: cv2.dilate(masks[i].astype(np.uint8), np.ones((21, 21), np.uint8)) > 0 for i in ids}

    def surf_h(i, cells):
        uv = scene.project_h(G[cells], tops[i])
        vis = in_mask(masks[i], uv)
        h = np.full(len(uv), np.nan)
        h[vis] = scene.h[np.round(uv[vis, 1]).astype(int), np.round(uv[vis, 0]).astype(int)]
        return h

    out = []
    for k, a in enumerate(ids):
        for b in ids[k + 1:]:
            if (adj[a] & masks[b]).sum() < 30 and (adj[b] & masks[a]).sum() < 30:
                continue
            score, hov = {}, {}
            for up, low in ((a, b), (b, a)):
                cells = V[up] & E[low]
                if not cells.any():
                    score[up], hov[up] = 0, np.nan
                    continue
                h = surf_h(up, cells)
                score[up] = int((np.isfinite(h) & (h >= tops[low] - 0.005)).sum())
                hov[up] = float(np.nanmedian(h)) if np.isfinite(h).any() else np.nan
            up = a if score[a] >= score[b] else b
            low = b if up == a else a
            if score[up] < config.OVERLAP_MIN_CELLS or score[up] < 2 * score[low]:
                continue
            # 排除「高的東西站在前面擋住後面的」
            st, cells = stats[up], V[up] & E[low]
            ov = set(map(tuple, np.round(G[cells] / cell).astype(int)))
            outside = np.array([tuple(q) not in ov for q in np.round(st["xy"] / cell).astype(int)])
            h_else = float(np.median(st["h"][outside])) if outside.sum() >= 20 else 0.0
            c_up = G[V[up]].mean(0)
            d = G[cells].mean(0) - c_up
            to_cam = scene.cam_xy - c_up
            to_cam /= np.linalg.norm(to_cam) + 1e-9
            far_side = float(d @ -to_cam) > 0.5 * float(np.linalg.norm(d))
            tall_front = tops[up] >= 0.06 and tops[up] >= 2 * tops[low]
            lifted = (hov[up] > h_else + LIFTED_DH_M or table_contact.get(up, 0) < CONTACT_MIN_PX
                      or not (far_side and tall_front))
            if lifted:
                out.append((up, low, f"俯視重疊 {score[up]} 格一致(反向 {score[low]})"))
    return out


def merge_occluded_halves(scene, masks, ids, stats, log=print):
    """同一個矮物體被壓在上面的 C 擋成兩段，SAM2 給了兩個 mask(A、B)→ 合併回一個。

    條件(全部成立)：A、B 都矮(頂 < 6cm)、頂部高度差 < 1.5cm、彼此幾乎不重疊；A、B 各自碰到 C；
    A∪B 的凸包扣掉 A、B 之後的「缺口」，至少一半被 C 蓋住；
    俯視時 A、B 排成一直線(橫向偏移 < 合起來寬度的一半)，而且兩段「橫向的寬度」差不多
    (同一個盒子的兩端一樣寬；兩個不同的東西剛好排在一起通常不會)。
    同時有好幾組符合時，先合併寬度最一致的那組。合併後，「證據 3：被切成兩段」就會判斷 C 壓在它上面。
    回傳 (新的 ids, {被併掉的 id: 原因})。
    """
    low = [i for i in ids if np.percentile(stats[i]["h"], 90) < SPLIT_MAX_TOP_M]
    touch = {i: cv2.dilate(masks[i].astype(np.uint8), np.ones((9, 9), np.uint8)) > 0 for i in ids}
    gone, why = set(), {}

    def width_along(xy, nrm):
        return float(np.ptp(np.percentile(xy @ nrm, [5, 95])))

    def score_pair(a, b):
        """符合條件就回傳 (寬度不一致的程度, C)，不符合回傳 None。"""
        ta, tb = (float(np.percentile(stats[i]["h"], 95)) for i in (a, b))
        if abs(ta - tb) > HALVES_MAX_DTOP_M:
            return None
        if (touch[a] & masks[b]).sum() > 0.2 * min(masks[a].sum(), masks[b].sum()):
            return None
        ca, cb = np.median(stats[a]["xy"], 0), np.median(stats[b]["xy"], 0)
        u = cb - ca
        L = float(np.linalg.norm(u))
        if L < 1e-3:
            return None
        u /= L
        nrm = np.array([-u[1], u[0]])
        wa, wb = width_along(stats[a]["xy"], nrm), width_along(stats[b]["xy"], nrm)
        w = width_along(np.vstack([stats[a]["xy"], stats[b]["xy"]]), nrm)
        if min(wa, wb) <= 0 or max(wa, wb) / min(wa, wb) > HALVES_MAX_WIDTH_RATIO:
            return None
        if w > HALVES_MAX_WIDTH_GROW * max(wa, wb) or abs(float((cb - ca) @ nrm)) > HALVES_MAX_OFFSET * w:
            return None
        ab = (masks[a] | masks[b]).astype(np.uint8)
        cs, _ = cv2.findContours(ab, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = np.zeros_like(ab)
        cv2.fillConvexPoly(hull, cv2.convexHull(np.vstack(cs)), 1)
        gap = (hull > 0) & ~(ab > 0)
        if gap.sum() < 0.1 * min(masks[a].sum(), masks[b].sum()):
            return None
        best = None
        for c in ids:
            if c in (a, b) or c in gone or not ((touch[c] & masks[a]).any() and (touch[c] & masks[b]).any()):
                continue
            frac = (gap & touch[c]).sum() / gap.sum()
            if frac >= SPLIT_MIN_GAP_FRAC and (best is None or frac > best[1]):
                best = (c, frac)
        if best is None:
            return None
        return max(wa, wb) / min(wa, wb), best[0]

    while True:
        cand = [i for i in low if i not in gone]
        found = []
        for k, a in enumerate(cand):
            for b in cand[k + 1:]:
                s = score_pair(a, b)
                if s is not None:
                    found.append((s[0], a, b, s[1]))
        if not found:
            break
        _, a, b, c = min(found)
        keep, drop = (a, b) if masks[a].sum() >= masks[b].sum() else (b, a)
        masks[keep] = masks[keep] | masks[drop]
        stats[keep] = mask_stats(scene, masks[keep])
        touch[keep] = touch[keep] | touch[drop]
        gone.add(drop)
        why[drop] = f"跟 #{keep} 是同一個物體(被 #{c} 擋成兩段)"
        log(f"  #{drop} 併進 #{keep}：同一個物體被 #{c} 擋成兩段")
    return [i for i in ids if i not in gone], why


def split_occlusion(masks, ids, stats):
    """證據 3：矮的 B 被 A 切成兩段。"""
    out = []
    low = [i for i in ids if np.percentile(stats[i]["h"], 90) < SPLIT_MAX_TOP_M]
    for b in low:
        mb = masks[b].astype(np.uint8)
        n, _ = cv2.connectedComponents(cv2.dilate(mb, np.ones((3, 3), np.uint8)))
        if n - 1 < 2:
            continue
        cs, _ = cv2.findContours(mb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = np.zeros_like(mb)
        cv2.fillConvexPoly(hull, cv2.convexHull(np.vstack(cs)), 1)
        gap = (hull > 0) & ~masks[b]
        if not gap.any():
            continue
        for a in low:
            if a != b and (gap & masks[a]).sum() / gap.sum() >= SPLIT_MIN_GAP_FRAC:
                out.append((a, b, f"#{b} 被 #{a} 切成兩段"))
    return out


def orientation(st):
    h, xy = st["h"], st["xy"]
    top = h >= np.percentile(h, 60)
    P = np.concatenate([xy[top], h[top, None]], 1).astype(float)
    tilt = None
    if len(P) >= 30:
        n = np.linalg.eigh((P - P.mean(0)).T @ (P - P.mean(0)))[1][:, 0]
        tilt = float(np.degrees(np.arccos(min(1.0, abs(n[2])))))
    (_, _), (rw, rl), ang = cv2.minAreaRect(xy.astype(np.float32) * 1000)
    if rw < rl:
        rw, rl, ang = rl, rw, ang + 90
    return tilt, [rw / 1000, rl / 1000], float(((ang + 90) % 180) - 90)


def classify(tilt):
    if tilt is None:
        return "unknown"
    return "flat" if tilt <= FLAT_TILT_DEG else ("tilted" if tilt <= EDGE_TILT_DEG else "edge_on")


def topo_order(ids, on, key, soft_above):
    above_of = {i: {a for a in ids if i in on.get(a, ())} for i in ids}
    remaining, order = set(ids), []
    while remaining:
        ready = [i for i in remaining if not (above_of[i] & remaining)] or list(remaining)
        ready = [i for i in ready if not (soft_above.get(i, set()) & remaining)] or ready
        ready.sort(key=key)
        order.append(ready[0])
        remaining.remove(ready[0])
    return order


def analyze(scene, masks, scores, arm=None, log=print):
    """masks: {id: bool(H,W)}。回傳 result dict(objects 依 pick order 排好)。"""
    stats, rejected, ids = {}, [], []
    for oid, m in masks.items():
        st = mask_stats(scene, m)
        stats[oid] = st
        arm_ov = float((m & arm).sum() / max(m.sum(), 1)) if arm is not None else None
        why = reject_reason(st, m.mean(), arm_ov)
        if why:
            rejected.append({"id": oid, "reason": why})
        else:
            ids.append(oid)
    ids, dup = dedupe(ids, masks, stats, scores)
    rejected += [{"id": k, "reason": v} for k, v in dup.items()]
    # 周圍一圈幾乎不是桌面/物體的小塊：手臂與線材之間露出的背景
    ring_bad = []
    for oid in ids:
        m = masks[oid]
        if m.mean() >= SUPPORT_RING_MAX_AREA:
            continue
        rpx = int(max(6, SUPPORT_RING_M * scene.K["fx"] / max(float(np.median(scene.depth[m])), 0.1)))
        ring = cv2.dilate(m.astype(np.uint8), np.ones((2 * rpx + 1,) * 2, np.uint8)).astype(bool) & ~m
        others = np.zeros_like(m)
        for k in ids:
            if k != oid:
                others |= masks[k]
        frac = float(((np.abs(scene.h) < 0.012) | others)[ring].mean()) if ring.any() else 1.0
        if frac < SUPPORT_RING_MIN:
            ring_bad.append(oid)
            rejected.append({"id": oid, "reason": f"周圍只有 {frac * 100:.0f}% 是桌面/物體"})
    ids = [i for i in ids if i not in ring_bad]
    for r in rejected:
        log(f"  剔除 #{r['id']}: {r['reason']}")
    ids, halves = merge_occluded_halves(scene, masks, ids, stats, log=log)
    rejected += [{"id": k, "reason": v} for k, v in halves.items()]

    union = np.zeros((scene.H, scene.W), bool)
    for m in masks.values():
        union |= m
    support, table_contact, contact_px = find_contacts(scene, masks, ids, union)
    on, edges = {}, []

    def add(up, low, method, why, cp=None):
        if low in on.get(up, set()) or up in on.get(low, set()):
            return
        on.setdefault(up, set()).add(low)
        if cp is None:
            ys, xs = np.nonzero(masks[up] & cv2.dilate(masks[low].astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool))
            cp = [float(xs.mean()), float(ys.mean())] if len(xs) else None
        edges.append({"above": up, "below": low, "method": method, "why": why, "point_px": cp})
        log(f"  #{up} 壓在 #{low} 上({method}：{why})")

    # 「被切成兩段」最可靠(看得到的兩段中間被另一個擋住 = 那個一定在上面)，先加；
    # 後面的接觸 / 俯視重疊證據如果方向相反就不會蓋過它(add 不接受反方向)
    for up, low, why in split_occlusion(masks, ids, stats):
        add(up, low, "split", why)
    for (a, b), n in support.items():
        if n < CONTACT_MIN_PX or support.get((b, a), 0) > n:
            continue
        if np.percentile(stats[a]["h"], 90) < np.percentile(stats[b]["h"], 90) + config.STACK_MIN_HEIGHT_GAP_M:
            continue
        add(a, b, "contact", f"接觸 {n} px", contact_px[(a, b)])
    for up, low, why in overlap_stacking(scene, masks, ids, stats, table_contact):
        add(up, low, "overlap", why)

    objs = {}
    for oid in ids:
        st, m = stats[oid], masks[oid]
        xy_c = np.median(st["xy"], 0)
        h_top, h_bot = float(np.percentile(st["h"], 95)), float(np.percentile(st["h"], 5))
        tilt, size, yaw = orientation(st)
        mu = cv2.moments(m.astype(np.uint8), binaryImage=True)
        ys, xs = np.nonzero(m)
        objs[oid] = {
            "id": oid, "bbox_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            "area_px": int(m.sum()), "sam2_score": scores[oid],
            "position_base_m": [float(xy_c[0]), float(xy_c[1]), h_top / 2],
            "height_top_m": h_top, "height_bottom_m": h_bot,
            "reach_m": float(np.hypot(*xy_c)), "footprint_size_m": size, "yaw_base_deg": yaw,
            "tilt_from_table_deg": tilt, "orientation_class": classify(tilt),
            "supported_by": sorted(int(b) for b in on.get(oid, ())),
            "supports": sorted(int(a) for a in ids if oid in on.get(a, ())),
            "on_table": table_contact.get(oid, 0) >= CONTACT_MIN_PX,
            "centroid_px": [mu["m10"] / mu["m00"], mu["m01"] / mu["m00"]],
        }
    # 疊在上面的物體：深度量出來的頂不可能比下面那個還矮 → 整個往上修正(由下往上傳)
    fixed = True
    while fixed:
        fixed = False
        for e in edges:
            up, low = objs[e["above"]], objs[e["below"]]
            need = low["height_top_m"] + config.STACKED_MIN_THICK_M - up["height_top_m"]
            if need > 0.002:
                up["height_top_m"] += need
                up["height_bottom_m"] += need
                up["position_base_m"][2] = up["height_top_m"] / 2
                up["height_fix_m"] = up.get("height_fix_m", 0.0) + need
                log(f"  #{e['above']} 壓在 #{e['below']}(頂 {low['height_top_m'] * 100:.1f}cm)上，量到的頂太矮，"
                    f"往上修正 {need * 100:.1f}cm")
                fixed = True
    # 緊貼(照片上 3cm 內)而且明顯比較高的 → 沒有硬性順序時先拿它
    near_px = 2 * int(scene.K["fx"] * NEAR_HIGHER_DIST_M / max(float(np.median(scene.depth[scene.depth > 0])), 0.1)) + 1
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (near_px, near_px))
    grown = {i: cv2.dilate(masks[i].astype(np.uint8), ker) > 0 for i in ids}
    top = {i: objs[i]["height_top_m"] for i in ids}
    soft = {i: {j for j in ids if j != i and top[j] > top[i] + NEAR_HIGHER_DTOP_M and (grown[j] & masks[i]).any()
                and i not in on.get(j, ()) and j not in on.get(i, ())} for i in ids}
    order = topo_order(ids, on, lambda i: objs[i]["reach_m"], soft)
    for r, oid in enumerate(order):
        objs[oid]["pick_rank"] = r + 1
    for r, oid in enumerate(order):
        o = objs[oid]
        log(f"  pick{r + 1}: #{oid} 頂 {o['height_top_m'] * 100:.1f}cm "
            f"{o['footprint_size_m'][0] * 100:.1f}×{o['footprint_size_m'][1] * 100:.1f}cm {o['orientation_class']}"
            + (f"，壓在 {o['supported_by']} 上" if o["supported_by"] else ""))
    return {"objects": [objs[i] for i in order], "pick_order": order, "stack_edges": edges,
            "rejected": rejected, "_stats": stats}
