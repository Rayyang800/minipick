"""執行一個夾取計畫(「C 字」動作)與自動迴圈。

  0. 檢查：計畫是剛規劃的(10 分鐘內)、手臂現在的角度跟拍照時一致(沒被人動過)
  1. 在空中原地轉 wrist_roll
  2. 夾爪開到需要的寬度(+5mm)
  3. 移到下降起點(安全高度)
  4. 垂直下降(每 5mm 一個路點)
  5. 一點一點閉合，碰到再多夾 5%
  6. 垂直上抬；夾爪又收 > 4% = 滑掉 → 回報失敗
  7. 到搬運高度 → 放置姿態 → 打開
  8. 回待命
"""
from __future__ import annotations

import time

import numpy as np

from . import config
from .arm import motion
from .calib import store


def check_fresh(plan, robot, max_age_s=600, max_dev_deg=3.0):
    if time.time() - plan.get("_t", 0) > max_age_s:
        return "計畫已超過 10 分鐘，請重新拍照規劃"
    q0 = plan.get("_q_at_plan")
    if q0 is not None and np.abs(robot.get_q() - np.asarray(q0)).max() > max_dev_deg:
        return "手臂在規劃後被動過，請重新拍照規劃"
    return None


def pose_q(p):
    return np.array([p["joints_deg"][j] for j in config.ARM_JOINTS])


def execute(robot, plan, log=print):
    """回傳 (成功?, 訊息)。"""
    err = check_fresh(plan, robot)
    if err:
        return False, err
    home, place = store.saved_pose("初始"), store.saved_pose("夾到旁邊放開")
    if home is None or place is None:
        return False, "沒有存「初始」和「夾到旁邊放開」兩個姿態(手臂分頁)"
    with robot.lock:
        robot.clear_abort()
        start = np.asarray(plan["descent"][0])
        q = robot.get_q()
        # 1. 原地轉手腕
        log("[exec] 1 原地轉 wrist_roll")
        motion.interpolate_move(robot, np.r_[q[:4], start[4]])
        # 2. 開夾爪
        log(f"[exec] 2 夾爪開到 {plan['gripper_pct']:.0f}%")
        open_pct = min(plan["gripper_pct"] + 3, config.GRIPPER_MAX_GRASP_PCT + 3)
        motion.move_gripper(robot, open_pct)
        # 3. 到下降起點
        log("[exec] 3 移到安全高度")
        _, e = motion.interpolate_move(robot, start)
        if e:
            return False, f"移到下降起點失敗：{e}"
        # 4. 垂直下降
        log("[exec] 4 垂直下降")
        _, e = motion.follow_waypoints(robot, plan["descent"])
        if e:
            motion.follow_waypoints(robot, plan["descent"][::-1])
            return False, f"下降時被擋住：{e}"
        # 5. 閉合
        g, touched = motion.close_until_contact(robot, open_pct)
        log(f"[exec] 5 夾爪 {g:.1f}%，{'夾到了' if touched else '沒碰到東西'}")
        # 6. 垂直上抬
        motion.follow_waypoints(robot, plan["lift"])
        g2 = robot.get_gripper()
        if not robot.fake and (g - g2 > config.GRIPPER_SLIP_PCT or not touched):
            motion.move_gripper(robot, open_pct)
            motion.interpolate_move(robot, pose_q(home))
            return False, "上抬後夾爪又收了(滑掉了)或沒夾到"
        # 7. 搬運：先抬到搬運高度(用 elbow/shoulder 往上收)再轉到放置點
        log("[exec] 7 搬運到放置點")
        q = robot.get_q()
        carry = np.r_[q[0], pose_q(home)[1:4], q[4]]
        motion.interpolate_move(robot, carry)
        motion.interpolate_move(robot, np.r_[pose_q(place)[0], carry[1:]])
        motion.interpolate_move(robot, pose_q(place))
        motion.move_gripper(robot, place.get("gripper_pct", 60))
        # 8. 回待命
        log("[exec] 8 回待命")
        motion.interpolate_move(robot, np.r_[robot.get_q()[0], pose_q(home)[1:]])
        motion.interpolate_move(robot, pose_q(home))
        motion.move_gripper(robot, 0)
        return True, "完成"
