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

speed 只套用在搬運段(1、3、7、8 和滑掉後回待命)。4 下降、5 閉合、6 上抬維持原本速度：
下降的「被擋住」判斷和閉合的碰觸判斷都是照原本速度調的。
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


def execute(robot, plan, log=print, speed=config.PICK_SPEED_DEFAULT):
    """回傳 (成功?, 訊息)。speed：搬運段的速度倍率(見 motion.speed_params)。"""
    err = check_fresh(plan, robot)
    if err:
        return False, err
    home, place = store.saved_pose("初始"), store.saved_pose("夾到旁邊放開")
    if home is None or place is None:
        return False, "沒有存「初始」和「夾到旁邊放開」兩個姿態(手臂分頁)"
    step, delay = motion.speed_params(speed)

    def transit(target):
        return motion.interpolate_move(robot, target, max_step=step, delay=delay)

    with robot.lock:
        robot.clear_abort()
        if abs(speed - 1.0) > 1e-6:
            log(f"[exec] 搬運速度 {speed:.2f}×(下降 / 上抬 / 閉合維持原速)")
        start = np.asarray(plan["descent"][0])
        q = robot.get_q()
        # 1. 原地轉手腕
        log("[exec] 1 原地轉 wrist_roll")
        _, e = transit(np.r_[q[:4], start[4]])
        if e:
            return False, f"原地轉手腕失敗：{e}(手腕上的線是不是被扭到了？)"
        # 2. 開夾爪
        log(f"[exec] 2 夾爪開到 {plan['gripper_pct']:.0f}%")
        open_pct = min(plan["gripper_pct"] + 3, config.GRIPPER_MAX_GRASP_PCT + 3)
        motion.move_gripper(robot, open_pct)
        # 3. 到下降起點
        log("[exec] 3 移到安全高度")
        pre = plan.get("pre_descent") or []
        if pre:                     # 直接移過去會掃到東西：先到更高處，再沿夾取方向直線下來
            _, e = transit(pre[0])
            if not e:
                _, e = motion.follow_waypoints(robot, pre + [plan["descent"][0]])
        else:
            _, e = transit(start)
        if e:
            return False, f"移到下降起點失敗：{e}"
        # 4. 垂直下降
        log("[exec] 4 垂直下降")
        _, e = motion.follow_waypoints(robot, plan["descent"])
        if e:
            motion.follow_waypoints(robot, plan["descent"][::-1])
            return False, f"下降時被擋住：{e}"
        # 5~6. 閉合 → 垂直上抬 → 檢查有沒有滑掉；滑掉就打開、沿原路下去再夾一次(跟原專題一樣，最多兩次)
        for attempt in (1, 2):
            g, touched = motion.close_until_contact(robot, open_pct)
            log(f"[exec] 5 夾爪 {g:.1f}%，{'夾到了' if touched else '沒碰到東西'}")
            motion.follow_waypoints(robot, plan["lift"])
            g2 = robot.get_gripper()
            slipped = not robot.fake and touched and g - g2 > config.GRIPPER_SLIP_PCT
            if robot.fake or (touched and not slipped):
                break
            if slipped:
                log(f"[exec] 6 抬起後夾爪從 {g:.1f}% 收到 {g2:.1f}%：滑掉了")
            if not touched or attempt == 2:
                motion.move_gripper(robot, open_pct)
                transit(pose_q(home))
                return False, ("上抬後滑掉了(重夾一次還是滑掉)" if slipped else "上抬後沒夾到(滑掉了或沒碰到東西)")
            log("[exec] 6 打開夾爪、沿原路下去再夾一次")
            motion.move_gripper(robot, open_pct)
            _, e = motion.follow_waypoints(robot, [plan["lift"][-1]] + plan["lift"][::-1][1:] + [plan["descent"][-1]])
            if e:
                return False, f"重新下去夾的時候被擋住：{e}"
        # 7. 搬運：夾著東西一律最多 1×(跟原專題一樣用慢速)，太快容易在半路甩掉
        cs = min(speed, config.CARRY_SPEED_MAX)
        c_step, c_delay = motion.speed_params(cs)

        def carry_move(target):
            return motion.interpolate_move(robot, target, max_step=c_step, delay=c_delay)

        log(f"[exec] 7 搬運到放置點" + (f"(夾著東西，速度 {cs:.2f}×)" if cs < speed else ""))
        q = robot.get_q()
        carry = np.r_[q[0], pose_q(home)[1:4], q[4]]
        carry_move(carry)
        carry_move(np.r_[pose_q(place)[0], carry[1:]])
        carry_move(pose_q(place))
        g3 = robot.get_gripper()
        if not robot.fake and g2 - g3 > config.GRIPPER_SLIP_PCT:
            log(f"[exec] 7 到放置點時夾爪從 {g2:.1f}% 收到 {g3:.1f}%：搬運途中掉了")
        motion.move_gripper(robot, place.get("gripper_pct", 60))
        # 8. 回待命
        log("[exec] 8 回待命")
        transit(np.r_[robot.get_q()[0], pose_q(home)[1:]])
        transit(pose_q(home))
        motion.move_gripper(robot, 0)
        return True, "完成"
