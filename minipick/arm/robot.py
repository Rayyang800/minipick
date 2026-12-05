"""手臂連線：真的 SO-101(LeRobot) 或假的(--no-arm，用來在沒有手臂的電腦上練習 UI 與規劃)。

兩者介面一樣：get_q() / get_gripper() / send(q_dict) / send_gripper(pct) / bounds()
角度都是 LeRobot use_degrees=True 的「馬達角度」(度，0 = 馬達校正時的中間位置)。
"""
from __future__ import annotations

import threading
import time

import numpy as np

from .. import config


class Abort(Exception):
    """按下網頁的「立刻停止」時，正在跑的動作丟這個例外。"""


class _Base:
    def __init__(self):
        self.lock = threading.RLock()        # 同一時間只允許一個動作
        self._abort = threading.Event()

    # 停止
    def request_abort(self):
        self._abort.set()

    def clear_abort(self):
        self._abort.clear()

    def check_abort(self):
        if self._abort.is_set():
            raise Abort("使用者按下停止")

    def get_q(self):
        obs = self.observe()
        return np.array([obs[f"{j}.pos"] for j in config.ARM_JOINTS])

    def get_gripper(self):
        return float(self.observe()["gripper.pos"])

    def send(self, q):
        q = np.asarray(q, float)
        lo, hi = self.bounds()
        q = np.clip(q, lo, hi)
        self.act({f"{j}.pos": float(v) for j, v in zip(config.ARM_JOINTS, q)})

    def send_gripper(self, pct):
        self.act({"gripper.pos": float(np.clip(pct, 0, 100))})


class RealRobot(_Base):
    def __init__(self, port=config.SERIAL_PORT, robot_id=config.ROBOT_ID):
        super().__init__()
        try:
            from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        except ImportError:      # 舊版 LeRobot 的路徑
            from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
        cfg = SO101FollowerConfig(port=port, id=robot_id, use_degrees=True,
                                  max_relative_target=config.MAX_RELATIVE_TARGET_DEG)
        self.f = SO101Follower(cfg)
        self.f.connect()     # 第一次連線會問要不要做馬達校正(lerobot-calibrate)
        try:                 # 夾爪力量上限 50%：夾不壞東西、也不會燒馬達
            self.f.bus.write("Max_Torque_Limit", "gripper", 500)
        except Exception:
            pass
        self._bounds = None
        self.fake = False

    def observe(self):
        return self.f.get_observation()

    def act(self, action):
        self.f.send_action(action)

    def bounds(self):
        """關節可動範圍：從 LeRobot 馬達校正檔的 range_min/max 換算(跟原專題 joint_deg_bounds 一樣)。"""
        if self._bounds is None:
            lo, hi = [], []
            for j in config.ARM_JOINTS:
                c = self.f.bus.calibration[j]
                mid = (c.range_min + c.range_max) / 2
                a, b = (c.range_min - mid) * 360 / 4095, (c.range_max - mid) * 360 / 4095
                lo.append(min(a, b))
                hi.append(max(a, b))
            self._bounds = (np.array(lo), np.array(hi))
        return self._bounds

    def gripper_load(self):
        try:
            return int(self.f.bus.read("Present_Load", "gripper", normalize=False))
        except Exception:
            return None

    def torque(self, on):
        (self.f.bus.enable_torque if on else self.f.bus.disable_torque)()

    def close(self):
        self.f.disconnect()


class FakeRobot(_Base):
    """沒有手臂時的替身：指令直接變成位置(每次最多走 max_relative_target)，夾爪碰不到東西。"""

    def __init__(self, q0=(0, -58, 59.5, -19, -101), gripper=0.0):
        super().__init__()
        self.q = np.array(q0, float)
        self.g = float(gripper)
        self.fake = True

    def observe(self):
        d = {f"{j}.pos": float(v) for j, v in zip(config.ARM_JOINTS, self.q)}
        d["gripper.pos"] = self.g
        return d

    def act(self, action):
        m = config.MAX_RELATIVE_TARGET_DEG
        for k, j in enumerate(config.ARM_JOINTS):
            if f"{j}.pos" in action:
                self.q[k] += np.clip(action[f"{j}.pos"] - self.q[k], -m, m)
        if "gripper.pos" in action:
            self.g = float(action["gripper.pos"])
        time.sleep(0.002)

    def bounds(self):
        return np.array([-110, -100, -97, -98, -160.0]), np.array([110, 100, 97, 98, 160.0])

    def gripper_load(self):
        return 0

    def torque(self, on):
        pass

    def close(self):
        pass


def connect(no_arm=False, log=print):
    if no_arm:
        log("[arm] --no-arm：使用假手臂")
        return FakeRobot()
    try:
        r = RealRobot()
        log(f"[arm] 已連線 {config.SERIAL_PORT}")
        return r
    except Exception as e:
        log(f"[arm] 連不上手臂({e})，改用假手臂")
        return FakeRobot()
