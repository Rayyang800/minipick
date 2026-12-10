"""夾取規劃：物體(pipeline 輸出) → 一組「手臂做得到」的關節路徑。

5 軸手臂的限制：shoulder_pan 決定手臂所在的垂直平面，夾爪只能在這個平面裡傾斜(正下 / 前傾 / 後傾)，
wrist_roll 決定兩指開合方向。所以我們不用 6-DoF 的夾取網路直接決定姿態，而是：

  1. 物體幾何：矮的(≤5cm)且直接放桌上 → mask 輪廓柱體(只用頂部高度一個數字)；其他 → 逐點深度
     俯視 PCA → 長軸 / 短軸 / 中心 / 頂部高度
  2. 候選：傾角 0/±20/±40/±60° × 開合方向(短軸 / 長軸 / 垂直手臂平面) × 位置(中心、沿長邊 ±20%)
  3. 每個候選：量兩指間寬度 → 開口 %(查夾爪開口表，> 55% 放棄)
              指尖高度 = max(下限, 桌面 + 頂 − 3cm)
  4. 驗證鏈(第一個全過的就用)：IK → 連桿離桌 → 直線下降(每 5mm 一個 IK，不能跳解)
              → 安全高度 → 夾爪 vs 其他物體 → 垂直上抬
夾爪座標系(gripper_frame_link)：原點 = 固定爪內側面，+z = 接近方向，活動爪在 −x 那一側。
"""
from __future__ import annotations

import numpy as np

from . import config
from .calib import store
from .geometry import table_height_at
from .kinematics import ArmModel, reach_of

DOWN = np.array([0.0, 0.0, -1.0])


# ── 1. 物體幾何 ───────────────────────────────────────────────────────────
def object_points(scene, mask, obj, cell=0.003):
    """回傳物體在底座座標的點 (N,3)，z = 離桌高度。"""
    top = max(obj["height_top_m"], 0.004)
    if top <= 0.05 and not obj["supported_by"]:
        # mask 輪廓柱體：桌面上一點屬於物體 ⟺ 它在「桌面高」和「頂部高」投影回照片都落在 mask 裡
        c = np.asarray(obj["position_base_m"][:2])
        r = max(obj["footprint_size_m"]) * 0.8 + 0.03
        gx, gy = np.meshgrid(np.arange(c[0] - r, c[0] + r, cell), np.arange(c[1] - r, c[1] + r, cell))
        G = np.stack([gx.ravel(), gy.ravel()], 1)
        ok = np.ones(len(G), bool)
        for h in (0.0, top):
            uv = np.round(scene.project_h(G, h)).astype(int)
            inside = (uv[:, 0] >= 0) & (uv[:, 0] < scene.W) & (uv[:, 1] >= 0) & (uv[:, 1] < scene.H)
            hit = np.zeros(len(G), bool)
            hit[inside] = mask[uv[inside, 1], uv[inside, 0]]
            ok &= hit
        if ok.sum() >= 20:
            P = G[ok]
            # 柱體：每個俯視點從 0 到 top 都是物體(取三層就夠防撞用)
            return np.vstack([np.column_stack([P, np.full(len(P), z)]) for z in (0.002, top / 2, top)])
    import cv2
    m = cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    ys, xs = np.nonzero(m if m.sum() > 50 else mask)
    # height_fix_m：疊在上面、深度量太矮的物體(spatial.analyze 修正過的量)
    return np.column_stack([scene.xy[ys, xs], scene.h[ys, xs] + obj.get("height_fix_m", 0.0)]).astype(float)


def shape_of(P):
    xy = P[:, :2]
    c0 = xy.mean(0)
    w, V = np.linalg.eigh(np.cov((xy - c0).T))
    long_ax, short_ax = V[:, 1], V[:, 0]
    a = (xy - c0) @ long_ax
    b = (xy - c0) @ short_ax
    lo_a, hi_a = np.percentile(a, [2, 98])
    lo_b, hi_b = np.percentile(b, [2, 98])
    center = c0 + long_ax * (lo_a + hi_a) / 2 + short_ax * (lo_b + hi_b) / 2
    return {"center": center, "long": long_ax, "short": short_ax, "length": hi_a - lo_a, "width": hi_b - lo_b,
            "top": float(np.percentile(P[:, 2], 95))}


# ── 夾爪開口表 ─────────────────────────────────────────────────────────────
def gap_to_pct(gap_m, table=None):
    t = store.gripper_table() if table is None else table
    pct, gap = t[:, 0], t[:, 1]
    if gap_m <= gap[0]:
        return float(pct[0])
    if gap_m >= gap[-1]:   # 往外線性外插
        return float(pct[-1] + (gap_m - gap[-1]) * (pct[-1] - pct[-2]) / (gap[-1] - gap[-2]))
    return float(np.interp(gap_m, gap, pct))


def pct_to_gap(pct, table=None):
    t = store.gripper_table() if table is None else table
    return float(np.interp(pct, t[:, 0], t[:, 1]))


# ── 碰撞小工具 ─────────────────────────────────────────────────────────────
def gripper_boxes(opening_m):
    """夾爪座標系裡的三個盒子 (lo, hi)：固定指、活動指、夾爪本體。"""
    fx, fy, fz = config.FINGER_BOX
    tip = config.GRIPPER_FINGERTIP_REACH_M
    fixed = (np.array([0.0, -fy / 2, tip - fz]), np.array([fx * 0.7, fy / 2, tip]))
    moving = (np.array([-opening_m - fx * 0.7, -fy / 2, tip - fz]), np.array([-opening_m, fy / 2, tip]))
    bx, by, bz = config.GRIPPER_BODY_BOX
    body = (np.array([-bx * 0.8, -by / 2, tip - fz - bz]), np.array([bx * 0.4, by / 2, tip - fz]))
    return {"fixed": fixed, "moving": moving, "body": body}


def box_dist(Pl, box):
    lo, hi = box
    d = np.maximum(np.maximum(lo - Pl, Pl - hi), 0)
    return np.linalg.norm(d, axis=1)


def min_clear(T, opening, P_base, parts=("fixed", "moving", "body")):
    if P_base is None or len(P_base) == 0:
        return np.inf
    Pl = (P_base - T[:3, 3]) @ T[:3, :3]
    near = np.linalg.norm(Pl, axis=1) < 0.2
    if not near.any():
        return np.inf
    boxes = gripper_boxes(opening)
    return float(min(box_dist(Pl[near], boxes[k]).min() for k in parts))


class Planner:
    def __init__(self, arm: ArmModel, tag_to_base, gap_table=None, joint_bounds=None):
        """joint_bounds：robot.bounds()(馬達校正的行程)，IK 只在這個範圍裡找(留 1° 餘量)。"""
        self.arm = arm
        self.bounds = None if joint_bounds is None else (np.asarray(joint_bounds[0]) + 1, np.asarray(joint_bounds[1]) - 1)
        if self.bounds is not None:
            # wrist_roll 轉到快 ±180° 時，手腕上的線會被扭到、拉住(實測轉到 -150° 就卡住)：規劃只用 ±WRIST_ROLL_MAX_DEG
            lo, hi = self.bounds[0].copy(), self.bounds[1].copy()
            lo[4], hi[4] = max(lo[4], -config.WRIST_ROLL_MAX_DEG), min(hi[4], config.WRIST_ROLL_MAX_DEG)
            self.bounds = (lo, hi)
        self.tb = tag_to_base
        self.gap_table = store.gripper_table() if gap_table is None else gap_table

    def table_z(self, xy):
        return float(table_height_at(xy[0], xy[1], self.tb))

    def to_base(self, P_rel):
        """離桌高度 → 底座 z(桌面是傾斜的 tag 平面)。"""
        P = np.array(P_rel, float)
        P[:, 2] = P[:, 2] + table_height_at(P[:, 0], P[:, 1], self.tb)
        return P

    # ── 2+3. 候選 ─────────────────────────────────────────────────────────
    def candidates(self, shp, obj, support_top):
        c, top = shp["center"], shp["top"]
        r = c - np.array(config.PAN_AXIS_XY)
        r = r / (np.linalg.norm(r) + 1e-9)
        side = np.cross([0, 0, 1.0], np.append(r, 0))[:2]
        tilts = [0, 20, -20, 40, -40, 60]
        if top > 0.04:
            tilts += [90]
        # 每個方向兩種擺法(夾爪轉 180°、固定 / 活動爪對調 = wrist_roll 差 180°)：一種轉到極限做不到時用另一種
        dirs = [("短軸", shp["short"], 0.15), ("短軸", -shp["short"], 0.15), ("長軸", shp["long"], 0.0),
                ("長軸", -shp["long"], 0.0), ("垂直手臂平面", side, 0.05), ("垂直手臂平面", -side, 0.05)]
        out = []
        for tilt in tilts:
            t = np.radians(tilt)
            approach = np.cos(t) * DOWN + np.sin(t) * np.append(r, 0)
            for name, d, bonus in dirs:
                offsets = [0.0]
                if name == "短軸" and shp["length"] > 0.06:
                    offsets += [0.2, -0.2]
                for off in offsets:
                    p = c + shp["long"] * off * shp["length"]
                    jaw = np.append(d, 0)
                    jaw = jaw - approach * (jaw @ approach)
                    if np.linalg.norm(jaw) < 0.3:
                        continue
                    jaw /= np.linalg.norm(jaw)
                    score = 1.0 - abs(tilt) / 120 + bonus - abs(off) * 0.3
                    out.append({"tilt": tilt, "dir": name, "offset": off, "xy": p, "approach": approach,
                                "jaw": jaw, "score": score})
        out.sort(key=lambda k: -k["score"])
        return out

    def width_between(self, P_rel, cand, tip_h):
        """開合方向上，兩指帶狀區裡物體點的 1~99 百分位寬度。"""
        jaw_h = cand["jaw"][:2] / (np.linalg.norm(cand["jaw"][:2]) + 1e-9)
        perp = np.array([-jaw_h[1], jaw_h[0]])
        d = P_rel[:, :2] - cand["xy"]
        band = (np.abs(d @ perp) < 0.015) & (P_rel[:, 2] > tip_h - 0.015)
        if band.sum() < 10:
            band = np.abs(d @ perp) < 0.015
        if band.sum() < 5:
            return None, None
        s = d[band] @ jaw_h
        lo, hi = np.percentile(s, [1, 99])
        return float(hi - lo), float((hi + lo) / 2)

    # ── 4. 驗證 ───────────────────────────────────────────────────────────
    def pose_for_tip(self, tip_base, approach, jaw, opening):
        """指尖位置 → 夾爪原點(固定爪在 +x 側，活動爪在 −x：原點往 +x 移半個開口)。"""
        x = -jaw          # gripper x 軸：從活動爪指向固定爪
        origin = tip_base - approach * config.GRIPPER_FINGERTIP_REACH_M + x * (opening / 2)
        return origin, x

    def solve(self, origin, approach, x, seed, local=False):
        q, pe, ae = self.arm.ik(origin, approach, x, q_seed=seed, local=local, bounds=self.bounds)
        return q, pe, ae

    def gripper_table_clear(self, q, opening):
        """夾爪三個盒子離(傾斜)桌面最近的距離。"""
        T = self.arm.fk(q)
        out = np.inf
        for lo, hi in gripper_boxes(opening).values():
            corners = np.array([[a, b, c] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])])
            Pw = corners @ T[:3, :3].T + T[:3, 3]
            out = min(out, float(np.min(Pw[:, 2] - table_height_at(Pw[:, 0], Pw[:, 1], self.tb))))
        return out

    def links_clear(self, q, opening):
        F = self.arm.frames(q)
        for T in F[1:-2]:      # 肩以後到手腕
            p = T[:3, 3]
            if p[2] - self.table_z(p[:2]) < config.LINK_TABLE_CLEAR_M:
                return False
        return self.gripper_table_clear(q, opening) >= 0.0009

    def transit_clear(self, qa, qb, opening, P):
        """照 motion.interpolate_move 的走法(每個關節同速、先到的先停)從 qa 走到 qb，
        途中夾爪離 P(其他物體的點)和桌面最近的距離。走法跟速度倍率無關，所以 2° 一步模擬就好。"""
        q, qb, out = np.asarray(qa, float), np.asarray(qb, float), np.inf
        for _ in range(400):
            d = qb - q
            if np.abs(d).max() < 0.5:
                break
            q = q + np.clip(d, -2.0, 2.0)
            out = min(out, min_clear(self.arm.fk(q), opening, P), self.gripper_table_clear(q, opening))
        return out

    def plan(self, obj, scene, masks, all_objects, q_now, log=print):
        """回傳 plan dict 或 {'ok': False, 'why': ...}。"""
        fails = {}
        shp_P_rel = object_points(scene, masks[obj["id"]], obj)
        shp = shape_of(shp_P_rel)
        if reach_of(shp["center"]) > config.VERTICAL_REACH_M + 0.06:
            return {"ok": False, "why": f"離轉軸 {reach_of(shp['center']) * 100:.0f}cm，太遠(請放近一點)"}
        # 其他物體的點(防撞)與支撐物
        others_rel = [object_points(scene, masks[o["id"]], o) for o in all_objects if o["id"] != obj["id"]]
        others = self.to_base(np.vstack(others_rel)) if others_rel else np.zeros((0, 3))
        support_top = max([o["height_top_m"] for o in all_objects if o["id"] in obj["supported_by"]], default=None)
        near_top = max([shp["top"]] + [float(P[:, 2].max()) for P in others_rel
                                       if len(P) and np.min(np.linalg.norm(P[:, :2] - shp["center"], axis=1)) < 0.10])
        safe_h = max(config.SAFE_MIN_M, near_top + config.SAFE_ABOVE_M)

        queue = self.candidates(shp, obj, support_top)
        deferred = set()
        while queue:
            cand = queue.pop(0)
            tilted = cand["tilt"] != 0
            lower = config.FINGERTIP_MIN_TILTED_M if tilted else config.FINGERTIP_MIN_ON_TABLE_M
            if support_top is not None:
                lower = max(lower, support_top + config.SUPPORT_EXTRA_M)
            tip_h = max(lower, shp["top"] - config.GRASP_DEPTH_FROM_TOP_M)
            if tip_h >= shp["top"] - 0.003:
                tip_h = max(shp["top"] * 0.5, shp["top"] - 0.01)      # 手指一定要比物體頂低
            width, mid = self.width_between(shp_P_rel, cand, tip_h)
            if width is None:
                fails["量不到寬度"] = fails.get("量不到寬度", 0) + 1
                continue
            opening = width + 2 * config.GRIPPER_SIDE_CLEAR_M + config.GRIPPER_FIXED_EXTRA_M
            pct = gap_to_pct(opening, self.gap_table)
            if pct > config.GRIPPER_MAX_GRASP_PCT:
                fails["太寬"] = fails.get("太寬", 0) + 1
                continue
            xy = cand["xy"] + cand["jaw"][:2] / (np.linalg.norm(cand["jaw"][:2]) + 1e-9) * mid
            tip = np.array([xy[0], xy[1], self.table_z(xy) + tip_h])
            tip_h = float(tip_h)
            origin, xaxis = self.pose_for_tip(tip, cand["approach"], cand["jaw"], opening)
            # (1) IK
            q_grasp, pe, ae = self.solve(origin, cand["approach"], xaxis, q_now)
            if pe > config.IK_POS_TOL_M or ae > config.IK_ANGLE_TOL_DEG:
                fails["IK 到不了"] = fails.get("IK 到不了", 0) + 1
                continue
            # 跟原專題一樣：兩種擺法(差 180°)挑 wrist_roll 轉得少的。這個要轉超過 90° 而另一種轉得少、
            # 又在範圍內 → 先讓另一種(緊接在後面的對調版)試
            roll_now, roll = float(np.asarray(q_now)[4]), float(q_grasp[4])
            alt = roll - 180.0 if roll > 0 else roll + 180.0
            key = (cand["tilt"], cand["dir"], cand["offset"])
            at_limit = abs(roll) >= config.WRIST_ROLL_MAX_DEG - 0.5     # 被範圍卡住：夾爪方向會歪
            if ((at_limit or (abs(roll - roll_now) > 90 and abs(alt - roll_now) < abs(roll - roll_now)
                              and abs(alt) <= config.WRIST_ROLL_MAX_DEG)) and key not in deferred):
                twin = next((k for k, c in enumerate(queue) if (c["tilt"], c["dir"], c["offset"]) == key), None)
                if twin is not None:
                    deferred.add(key)
                    queue.insert(twin + 1, cand)
                    continue
            # 開合方向一定要對準(IK 的角度容許 15° 是給接近方向用的；開合方向歪了會夾到邊角或撞到)
            jaw_err = np.degrees(np.arccos(np.clip(abs(float(self.arm.fk(q_grasp)[:3, 0] @ xaxis)), -1, 1)))
            if jaw_err > config.JAW_ALIGN_TOL_DEG:
                fails["手腕轉不到(開合方向會歪)"] = fails.get("手腕轉不到(開合方向會歪)", 0) + 1
                continue
            # 桌面是斜的、斜著夾時活動爪比指尖低：夾爪最低點離桌 < 1mm 就整個沿接近方向往回提
            for _ in range(2):
                lack = 0.001 - self.gripper_table_clear(q_grasp, opening)
                if lack <= 0 or lack > 0.03:
                    break
                origin = origin - cand["approach"] * (lack + 0.0005) / max(abs(cand["approach"][2]), 0.3)
                tip_h += lack + 0.0005
                q_grasp, pe, ae = self.solve(origin, cand["approach"], xaxis, q_grasp, local=True)
            if tip_h >= shp["top"] - 0.002:
                fails["手指會高過物體頂"] = fails.get("手指會高過物體頂", 0) + 1
                continue
            # (2) 夾取姿態離桌
            if not self.links_clear(q_grasp, opening):
                fails["碰桌面"] = fails.get("碰桌面", 0) + 1
                continue
            # (3) 直線下降(反過來算：從夾取點沿 −approach 往回，到安全高度)
            path, q_prev, ok = [q_grasp], q_grasp, True
            o = origin.copy()
            while True:
                o = o - cand["approach"] * config.DESCENT_STEP_M
                tip_now = o + cand["approach"] * config.GRIPPER_FINGERTIP_REACH_M
                q, pe, ae = self.solve(o, cand["approach"], xaxis, q_prev, local=True)
                if pe > config.IK_POS_TOL_M or ae > config.IK_ANGLE_TOL_DEG or np.abs(q - q_prev).max() > config.MAX_RELATIVE_TARGET_DEG:
                    ok = False
                    break
                path.append(q)
                q_prev = q
                if tip_now[2] - self.table_z(tip_now[:2]) >= safe_h:
                    break
                if len(path) > 80:
                    ok = False
                    break
            o_top = o.copy()              # 下降起點的夾爪原點
            if not ok:
                fails["下降做不到"] = fails.get("下降做不到", 0) + 1
                continue
            descent = path[::-1]          # 從安全高度往下
            # (4) 防撞：下降途中手指離其他物體 ≥ 5mm、本體 ≥ 1cm
            bad = False
            for q in descent:
                T = self.arm.fk(q)
                if (min_clear(T, opening, others, ("fixed", "moving")) < config.CLEAR_DESCENT_FINGER_M
                        or min_clear(T, opening, others, ("body",)) < config.CLEAR_DESCENT_BODY_M):
                    bad = True
                    break
            if bad:
                fails["會撞到別的物體"] = fails.get("會撞到別的物體", 0) + 1
                continue
            # (5) 垂直上抬
            lift, q_prev, o = [], q_grasp, origin.copy()
            for _ in range(int(config.LIFT_M / 0.01)):
                o = o + np.array([0, 0, 0.01])
                q, pe, ae = self.solve(o, cand["approach"], xaxis, q_prev, local=True)
                if pe > config.IK_POS_TOL_M or np.abs(q - q_prev).max() > config.MAX_RELATIVE_TARGET_DEG:
                    break
                lift.append(q)
                q_prev = q
            if len(lift) < 4:
                fails["上抬做不到"] = fails.get("上抬做不到", 0) + 1
                continue
            # (6) 接近：快速的搬運只到「下降起點再往上至少 4cm」，最後這段沿夾取方向直線、用原速下來
            #     (快速移動時重的關節會落後、實際路線比模擬的低；靠近物體的這段一定要慢)。
            #     快速段途中不能掃到東西(包括要夾的這個)，不夠就再往上加，最多高 8cm。
            allP = np.vstack([others, self.to_base(shp_P_rel)])
            q_roll = np.r_[np.asarray(q_now, float)[:4], descent[0][4]]
            pre, q_prev, o2, ok = [], descent[0], o_top.copy(), False
            min_n = int(config.APPROACH_MIN_M / config.DESCENT_STEP_M)
            for _ in range(int(0.08 / config.DESCENT_STEP_M)):
                o2 = o2 - cand["approach"] * config.DESCENT_STEP_M
                q, pe, ae = self.solve(o2, cand["approach"], xaxis, q_prev, local=True)
                if pe > config.IK_POS_TOL_M or ae > config.IK_ANGLE_TOL_DEG or np.abs(q - q_prev).max() > config.MAX_RELATIVE_TARGET_DEG:
                    break
                pre.append(q)
                q_prev = q
                if len(pre) >= min_n and len(pre) % 2 == 0 and \
                        self.transit_clear(q_roll, q, opening, allP) >= config.CLEAR_TRANSIT_M:
                    ok = True
                    break
            if not ok:
                if self.transit_clear(q_roll, descent[0], opening, allP) < config.CLEAR_TRANSIT_M:
                    fails["移過去途中會掃到東西"] = fails.get("移過去途中會掃到東西", 0) + 1
                    continue
                pre = []                  # 往上延伸做不到(到手臂極限)，但直接移過去夠遠：照舊
            pre = pre[::-1]               # 從高處往下到下降起點
            if len(pre) > min_n:
                log(f"[plan] #{obj['id']}：直接移過去會掃到東西，改從高 {len(pre) * config.DESCENT_STEP_M * 100:.0f}cm 處直線下來")
            log(f"[plan] #{obj['id']}：傾角 {cand['tilt']}°、沿{cand['dir']}夾、開口 {opening * 100:.1f}cm({pct:.0f}%)、"
                f"指尖離桌 {tip_h * 100:.1f}cm、安全高度 {safe_h * 100:.0f}cm")
            return {"ok": True, "object_id": obj["id"], "tilt_deg": cand["tilt"], "jaw_dir": cand["dir"],
                    "opening_m": opening, "gripper_pct": pct, "tip_base_m": tip.tolist(),
                    "tip_above_table_m": tip_h, "safe_height_m": safe_h,
                    "descent": [q.tolist() for q in descent],
                    "pre_descent": [q.tolist() for q in pre], "lift": [q.tolist() for q in lift],
                    "q_grasp": q_grasp.tolist(), "object_top_m": shp["top"]}
        why = "、".join(f"{k} {v}" for k, v in sorted(fails.items(), key=lambda kv: -kv[1])) or "沒有候選"
        return {"ok": False, "why": why}
