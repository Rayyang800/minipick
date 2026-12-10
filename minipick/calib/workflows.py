"""會動手臂的校正流程(網頁「校正」分頁呼叫)。每一個都：手臂鎖、可以按停止、結果先給人看再存。

  webcam 自動校正  kinematic_session → solve → save_kinematic
  快捷校正         quick_session → save_quick
  碰桌面校正       touch_session → save_touch
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from .. import config, tags
from ..arm import motion
from ..geometry import table_height_at
from ..kinematics import ArmModel, URDFChain, pan_angle_for
from . import handeye, store


def _home(robot):
    p = store.saved_pose("初始")
    if p is None:
        raise RuntimeError("先在「手臂」分頁存一個名為「初始」的待命姿態")
    return np.array([p["joints_deg"][j] for j in config.ARM_JOINTS])


def _grab_poses(cam, und, K, n, after, stats=None):
    """拍 n 張，回傳兩個 tag 都看得到的 [(table_pose, ee_pose)]。
    stats(dict)會累計每種狀況的張數，給「這個姿態不用」的訊息說明原因。"""
    out = []
    t = after
    for _ in range(n):
        f = und(cam.read(fresh_after=t))
        t = time.time()
        d = tags.detect_both(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), K)
        if stats is not None:
            for key, name in (("table", "桌面 tag"), ("ee", "夾爪 tag")):
                if not d["seen"][key]:
                    stats[f"沒看到{name}"] = stats.get(f"沒看到{name}", 0) + 1
                elif d[key] is None:
                    stats[f"{name}姿態是鏡射解"] = stats.get(f"{name}姿態是鏡射解", 0) + 1
        if d["table"] is not None and d["ee"] is not None:
            out.append(((d["table"]["R"], d["table"]["t"]), (d["ee"]["R"], d["ee"]["t"])))
    return out


def _why(stats, n):
    return "、".join(f"{k} {v}/{n}" for k, v in stats.items()) or "原因不明"


def kinematic_session(robot, cam, und, log=print, frames_per_pose=6, settle_s=1.0):
    """第 1 階段：待命附近 20 個姿態。第 2 階段(有舊的 tag_to_base 才做)：伸向桌面 8 個點。
    回傳 (M_list, q_list)。"""
    K = und.K
    home = _home(robot)
    lo, hi = robot.bounds()
    targets = []
    for d in handeye.POSE_DELTAS_DEG:
        q = home.copy()
        for j, v in d.items():
            q[config.ARM_JOINTS.index(j)] += v
        if np.all(q > lo + 2) and np.all(q < hi - 2):
            targets.append(q)
    tb = store.tag_to_base()
    if tb is not None:          # 伸向桌面：夾爪朝下、指尖離桌 8cm，這樣零點偏移才觀測得到
        arm = ArmModel.from_calibration()
        for x, y in [(0.16, 0.0), (0.20, 0.06), (0.20, -0.06), (0.24, 0.0), (0.18, 0.10), (0.18, -0.10),
                     (0.26, 0.05), (0.26, -0.05)]:
            p = np.array([x, y, float(table_height_at(x, y, tb)) + 0.08])
            q, pe, ae = arm.ik(p, approach=np.array([0, 0, -1.0]), q_seed=home)
            if pe < 0.005 and np.all(q > lo + 2) and np.all(q < hi - 2):
                targets.append(q)
    M_list, q_list = [], []
    with robot.lock:
        robot.clear_abort()
        for i, q in enumerate(targets):
            log(f"[校正] 姿態 {i + 1}/{len(targets)}")
            motion.interpolate_move(robot, q)
            time.sleep(settle_s)
            stats = {}
            obs = _grab_poses(cam, und, K, frames_per_pose, time.time(), stats)
            if len(obs) < 3:
                log(f"  兩個 tag 同時看到的只有 {len(obs)} 張，這個姿態不用({_why(stats, frames_per_pose)})")
                continue
            try:
                Ms = [handeye.compute_M(tp, ep) for tp, ep in obs]
                M_list.append(handeye.average_poses([m[0] for m in Ms], [m[1] for m in Ms]))
            except ValueError as e:      # 保險：單一姿態算壞了就跳過，不要讓整個校正失敗
                log(f"  這個姿態的 tag 姿態算不出來，不用({e.__class__.__name__})")
                continue
            q_list.append(robot.get_q())
        motion.interpolate_move(robot, home)
    if len(M_list) < 8:
        raise RuntimeError(f"只有 {len(M_list)} 個姿態有效(至少 8 個)：EE tag 是不是被擋住或太斜？")
    return M_list, q_list


def solve_kinematic(M_list, q_list):
    r = handeye.solve_kinematic(URDFChain(), M_list, q_list)
    r["tilt_deg"] = handeye.table_tilt_deg(r["X"])
    return r


def save_kinematic(r):
    store.save("tag_to_base.json", {"calibrated": True, "method": "kinematic", "R": r["X"][0], "t": r["X"][1],
                                    "rmse_pos_mm": r["rmse_pos_mm"]})
    store.save("ee_tag_offset.json", {"R": r["Y"][0], "t": r["Y"][1]})
    store.save("joint_offsets.json", {"offsets_deg": r["offsets_deg"], "sigma_offsets_deg": r["sigma_offsets_deg"]})
    # 零點變了，碰桌面修正是用舊模型量的 → 停用，請重做
    p = store.path("table_touch.json")
    if p.is_file():
        p.rename(p.with_suffix(".json.old"))


def quick_session(robot, cam, und, n=12, log=print):
    y = store.load("ee_tag_offset.json")
    if y is None:
        raise RuntimeError("快捷校正要沿用 webcam 自動校正解出的夾爪 tag 位置，請先做一次自動校正")
    Y = (np.asarray(y["R"]), np.asarray(y["t"]))
    home = _home(robot)
    with robot.lock:
        if np.abs(robot.get_q() - home).max() > 2.0:
            raise RuntimeError("手臂不在待命姿態，先按「回待命」")
        time.sleep(0.5)
        frames = _grab_poses(cam, und, und.K, n, time.time())
        q = robot.get_q()
    if len(frames) < 6:
        raise RuntimeError(f"兩個 tag 都看到的只有 {len(frames)} 張(至少 6)")
    X, spread, tilt = handeye.solve_quick(ArmModel.from_calibration(), q, frames, Y)
    old = store.tag_to_base()
    shift = None
    if old is not None:
        p_tag = X[0].T @ (np.array([0.2, 0, 0]) - X[1])
        shift = float(np.linalg.norm(old[0] @ p_tag + old[1] - np.array([0.2, 0, 0])) * 1000)
    log(f"[快捷] {len(frames)} 張，分散 {spread:.1f}mm，桌面傾角 {tilt:.1f}°" + (f"，跟舊的差 {shift:.0f}mm" if shift else ""))
    return {"X": X, "spread_mm": spread, "tilt_deg": tilt, "shift_mm": shift, "n": len(frames),
            "ok": spread <= config.QUICK_CALIB_MAX_NOISE_M * 1000}


def save_quick(r):
    if not r["ok"]:
        raise RuntimeError(f"分散 {r['spread_mm']:.1f}mm > 3mm，不能存(畫面不穩？tag 有反光？)")
    store.save("tag_to_base.json", {"calibrated": True, "method": "quick", "R": r["X"][0], "t": r["X"][1]})


# ── 碰桌面校正 ────────────────────────────────────────────────────────────
def probe_points(roi):
    if roi and roi.get("enabled"):
        c, s, a = np.asarray(roi["center_m"]), np.asarray(roi["size_m"]), np.radians(roi.get("yaw_deg", 0))
        ex, ey = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        cand = [c + fx * s[0] * ex + fy * s[1] * ey for fx, fy in
                ((0, 0), (.35, .35), (.35, -.35), (-.35, .35), (-.35, -.35), (.35, 0), (-.35, 0))]
    else:
        cand = [np.array(p) for p in ((0.20, 0.0), (0.25, 0.06), (0.25, -0.06), (0.16, 0.08), (0.16, -0.08))]
    axis = np.array(config.PAN_AXIS_XY)
    out = []
    for p in cand:
        r = np.linalg.norm(p - axis)
        if r > 0.26:
            p = axis + (p - axis) * 0.26 / r
        if r >= 0.12 and all(np.linalg.norm(p - q) >= 0.04 for q in out):
            out.append(p)
    return out


def touch_session(robot, log=print):
    """在每個點：指尖垂直往下，每步 0.5mm，「實際指尖比指令高出 3mm」= 碰到桌面。
    e = 碰到時模型算的指尖高度 − 模型的桌面高度。原專題量到手指比 URDF 短約 1.7cm 時 e 就是 +17mm。"""
    tb = store.tag_to_base()
    if tb is None:
        raise RuntimeError("先做 webcam 自動校正或快捷校正")
    raw = ArmModel.from_calibration()
    raw.touch_plane = None                       # 用沒有修正的模型量
    home = _home(robot)
    results = []
    down = np.array([0, 0, -1.0])
    with robot.lock:
        robot.clear_abort()
        for xy in probe_points(store.roi()):
            tz = float(table_height_at(xy[0], xy[1], tb))
            above = np.array([xy[0], xy[1], tz + 0.04])
            q, pe, _ = raw.ik(above - down * config.GRIPPER_FINGERTIP_REACH_M, down, q_seed=home)
            if pe > 0.005:
                results.append({"x": float(xy[0]), "y": float(xy[1]), "error": "IK 到不了"})
                continue
            motion.interpolate_move(robot, q)
            z_cmd = tz + 0.015
            q_cmd = q
            for z in np.arange(tz + 0.04, z_cmd, -0.005):           # 先快速下到 1.5cm
                q_cmd, _, _ = raw.ik(np.array([xy[0], xy[1], z]) - down * config.GRIPPER_FINGERTIP_REACH_M, down,
                                     q_seed=q_cmd, local=True)
                motion.interpolate_move(robot, q_cmd, tol=0.5)
            time.sleep(0.5)
            lag0 = raw.fingertip(robot.get_q())[2] - raw.fingertip(q_cmd)[2]
            hit = None
            while z_cmd > tz - config.TOUCH_MAX_BELOW_M:
                robot.check_abort()
                z_cmd -= config.TOUCH_STEP_M
                q_cmd, _, _ = raw.ik(np.array([xy[0], xy[1], z_cmd]) - down * config.GRIPPER_FINGERTIP_REACH_M, down,
                                     q_seed=q_cmd, local=True)
                robot.send(q_cmd)
                time.sleep(0.06)
                z_act = raw.fingertip(robot.get_q())[2]
                if (z_act - raw.fingertip(q_cmd)[2]) - lag0 > config.TOUCH_LAG_M:
                    hit = z_act
                    break
            motion.interpolate_move(robot, q)
            if hit is None:
                results.append({"x": float(xy[0]), "y": float(xy[1]), "error": "探到下限都沒碰到"})
            else:
                results.append({"x": float(xy[0]), "y": float(xy[1]), "e_m": float(hit - tz)})
                log(f"[碰桌面] ({xy[0] * 100:.0f},{xy[1] * 100:.0f})cm：e = {(hit - tz) * 1000:+.1f}mm")
        motion.interpolate_move(robot, home)
    return fit_touch(results)


def fit_touch(results):
    ok = [r for r in results if "e_m" in r]
    if not ok:
        return {"ok": False, "results": results}
    if len(ok) >= 3:
        med = np.median([r["e_m"] for r in ok])
        ok = [r for r in ok if abs(r["e_m"] - med) < 0.006]
    A = np.array([[1, r["x"], r["y"]] for r in ok])
    e = np.array([r["e_m"] for r in ok])
    if len(ok) >= 4 and np.ptp(A[:, 1]) > 0.04 and np.ptp(A[:, 2]) > 0.04:
        coef = np.linalg.lstsq(A, e, rcond=None)[0]
    else:
        coef = np.array([e.mean(), 0, 0])
    return {"ok": True, "plane": coef.tolist(), "n": len(ok), "mean_e_m": float(e.mean()),
            "rms_residual_m": float(np.sqrt(np.mean((e - A @ coef) ** 2))), "results": results}


def save_touch(r):
    store.save("table_touch.json", {k: r[k] for k in ("plane", "n", "mean_e_m", "rms_residual_m", "results")})


def pixels_to_base_xy(px, K, camera_to_tag, tag_to_base):
    """去畸變後畫面上的像素 (N,2) → 打到桌面(桌面 tag 的平面)的點，回傳底座座標 (N,2)。"""
    from ..geometry import camera_to_base
    px = np.atleast_2d(np.asarray(px, float))
    R, t = camera_to_tag
    d = np.column_stack([(px[:, 0] - K["cx"]) / K["fx"], (px[:, 1] - K["cy"]) / K["fy"], np.ones(len(px))])
    n = np.asarray(R)[:, 2]                  # tag 平面的法向量(相機座標)
    nd = d @ n
    if np.any(np.abs(nd) < 1e-6):
        raise ValueError("有一個點的視線跟桌面平行")
    s = (np.asarray(t) @ n) / nd             # 視線 P = s·d 與平面 n·(P - t) = 0 的交點
    if np.any(s <= 0):
        raise ValueError("有一個點不在桌面上(在地平線以上)")
    return camera_to_base(d * s[:, None], camera_to_tag, tag_to_base)[:, :2]


def roi_from_points(xy):
    """底座座標的點 → ROI。2 點 = 對角(不轉)；3 點以上 = 包住它們的最小矩形(可以轉)。"""
    xy = np.asarray(xy, float)
    if len(xy) < 2:
        raise ValueError("至少要 2 個點")
    if len(xy) == 2:
        c, size, yaw = xy.mean(0), np.abs(xy[1] - xy[0]), 0.0
    else:
        (cx, cy), (w, h), ang = cv2.minAreaRect((xy * 1000).astype(np.float32))
        while ang > 45:
            ang, w, h = ang - 90, h, w
        while ang <= -45:
            ang, w, h = ang + 90, h, w
        c, size, yaw = np.array([cx, cy]) / 1000, np.array([w, h]) / 1000, float(ang)
    return {"enabled": True, "center_m": np.round(c, 3).tolist(), "size_m": np.round(size, 3).tolist(),
            "yaw_deg": round(yaw, 1)}


def roi_reach_warnings(roi):
    """ROI 四個角離 pan 轉軸 > 28cm(往下夾的極限)，或太靠近底座，就提醒。"""
    out = []
    for c in store.roi_corners(roi):
        r = np.hypot(c[0] - config.PAN_AXIS_XY[0], c[1] - config.PAN_AXIS_XY[1])
        if r > config.VERTICAL_REACH_M:
            out.append(f"角 ({c[0] * 100:.0f},{c[1] * 100:.0f})cm 離轉軸 {r * 100:.0f}cm > 28cm")
        elif r < config.ROI_MIN_RADIUS_M:
            out.append(f"角 ({c[0] * 100:.0f},{c[1] * 100:.0f})cm 離轉軸只有 {r * 100:.0f}cm，太靠近手臂底座")
    if min(roi["size_m"]) < 0.05:
        out.append(f"ROI 只有 {roi['size_m'][0] * 100:.0f}×{roi['size_m'][1] * 100:.0f}cm，太小(單位是公尺嗎？)")
    return out


__all__ = ["kinematic_session", "solve_kinematic", "save_kinematic", "quick_session", "save_quick",
           "touch_session", "save_touch", "roi_reach_warnings", "pan_angle_for"]
