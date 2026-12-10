"""動作原語。全部是「閉迴路小步走」：每一步重新讀實際位置，最多走 SLOW_STEP_DEG。

interpolate_move     走到一個關節目標(每步 ≤ 6°、間隔 0.08s)，卡住就停
follow_waypoints     沿一串密集路點走(直線下降用)，路點間補到 ≤ 2°，落後太多 = 被擋住 → 停
move_gripper         夾爪慢慢開/關
speed_params         搬運速度倍率 → (每步角度, 每步間隔)，只給執行夾取的搬運段用
close_until_contact  夾爪每次關 0.5%，實際位置落後指令 2.5% = 碰到東西 → 再夾 5% 就停
"""
from __future__ import annotations

import time

import numpy as np

from .. import config


SAG_STALL_ITERS = 8


def interpolate_move(robot, target, max_step=config.SLOW_STEP_DEG, delay=config.STEP_DELAY_S,
                     tol=0.8, stall_iters=40, max_iters=600):
    target = np.asarray(target, float)
    best, stall = np.inf, 0
    for _ in range(max_iters):
        robot.check_abort()
        q = robot.get_q()
        d = target - q
        err = float(np.abs(d).max())
        if err <= tol:
            return q, None
        if err < best - 0.05:
            best, stall = err, 0
        else:
            stall += 1
            # 差距已經在重力下垂範圍內：等 8 步沒進步就當成到了(以前一律等 40 步，每段白等約 3 秒)
            if stall >= (SAG_STALL_ITERS if err <= config.SAG_TOL_DEG else stall_iters):
                j = config.ARM_JOINTS[int(np.abs(d).argmax())]
                if err <= config.SAG_TOL_DEG:
                    print(f"[motion] {j} 停在差 {err:.1f}°(重力下垂，當成到了)")
                    return q, None
                return q, f"{j} 卡在差 {err:.1f}°(被擋住或到極限)"
        robot.send(q + np.clip(d, -max_step, max_step))
        time.sleep(delay if not robot.fake else 0.0)
    return robot.get_q(), "沒有收斂"


def speed_params(speed=config.PICK_SPEED_DEFAULT):
    """速度倍率 → (max_step, delay)。1.0 剛好是預設的 SLOW_STEP_DEG / STEP_DELAY_S。

    每步最多 MAX_RELATIVE_TARGET_DEG(LeRobot 也會擋這個值)，再快就縮短每步間隔，
    所以關節空間的走法(每個關節等速、先到的先停)跟原本一樣，只是時間縮短。
    """
    s = float(np.clip(speed, config.PICK_SPEED_MIN, config.PICK_SPEED_MAX))
    step = min(config.SLOW_STEP_DEG * s, config.MAX_RELATIVE_TARGET_DEG)
    deg_per_s = config.SLOW_STEP_DEG / config.STEP_DELAY_S * s
    return step, step / deg_per_s


def densify(waypoints, step=config.FOLLOW_DENSE_STEP_DEG):
    out = [np.asarray(waypoints[0], float)]
    for wp in waypoints[1:]:
        wp = np.asarray(wp, float)
        n = int(np.ceil(np.abs(wp - out[-1]).max() / step))
        out += [out[-1] + (wp - out[-1]) * i / n for i in range(1, n)] + [wp]
    return out


def follow_waypoints(robot, waypoints, max_step=config.SLOW_STEP_DEG, delay=config.STEP_DELAY_S, max_lag=5.0):
    """回傳 (實際位置, 錯誤訊息或 None)。"""
    wps = densify(waypoints)
    for k, wp in enumerate(wps[:-1]):
        robot.check_abort()
        q = robot.get_q()
        lag = float(np.abs(wp - q).max())
        if k > 0 and lag > max_lag + max_step:
            j = config.ARM_JOINTS[int(np.abs(wp - q).argmax())]
            return q, f"第 {k} 個路點落後 {lag:.1f}°({j} 跟不上，可能被擋住)"
        robot.send(q + np.clip(wp - q, -max_step, max_step))
        time.sleep(delay if not robot.fake else 0.0)
    q, err = interpolate_move(robot, wps[-1], max_step, delay)
    return q, err


def move_gripper(robot, pct, step=1.0, delay=0.02):
    cur = robot.get_gripper()
    for p in np.linspace(cur, pct, max(2, int(abs(pct - cur) / step) + 1))[1:]:
        robot.check_abort()
        robot.send_gripper(p)
        time.sleep(delay if not robot.fake else 0.0)
    return robot.get_gripper()


def close_until_contact(robot, start_pct):
    """回傳 (實際 %, 有沒有夾到東西)。"""
    pct = float(start_pct)
    while pct > 0:
        robot.check_abort()
        pct = max(0.0, pct - config.GRIPPER_CLOSE_STEP_PCT)
        robot.send_gripper(pct)
        time.sleep(config.GRIPPER_CLOSE_STEP_S if not robot.fake else 0.0)
        actual = robot.get_gripper()
        if actual - pct > config.GRIPPER_CONTACT_LAG_PCT:
            robot.send_gripper(max(0.0, actual - config.GRIPPER_SQUEEZE_PCT))
            time.sleep(0.4)
            return robot.get_gripper(), True
    time.sleep(0.4 if not robot.fake else 0)
    actual = robot.get_gripper()
    return actual, actual > 5.0
