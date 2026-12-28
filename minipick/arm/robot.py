"""手臂連線：真的 SO-101(LeRobot) 或假的(--no-arm，用來在沒有手臂的電腦上練習 UI 與規劃)。

兩者介面一樣：get_q() / get_gripper() / send(q_dict) / send_gripper(pct) / bounds()
角度都是 LeRobot use_degrees=True 的「馬達角度」(度，0 = 馬達校正時的中間位置)。
"""
from __future__ import annotations

import sys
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
        self._pause = threading.Event()

    # 停止 / 暫停
    def request_abort(self):
        self._abort.set()
        self._pause.clear()

    def clear_abort(self):
        self._abort.clear()

    def set_pause(self, on):
        """暫停：每個動作原語每一步都會呼叫 check_abort()，暫停中就停在那裡等(馬達扭力保持，原地撐住)。"""
        (self._pause.set if on else self._pause.clear)()

    @property
    def paused(self):
        return self._pause.is_set()

    def check_abort(self):
        while self._pause.is_set() and not self._abort.is_set():
            time.sleep(0.05)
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
    def __init__(self, port, robot_id=config.ROBOT_ID):
        super().__init__()
        self.port = port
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
        self._set_p_gains()
        self._bounds = None
        self.fake = False
        # 串列埠同一時間只能有一個人用：網頁即時畫面(畫骨架)、狀態輪詢和校正 / 執行的動作
        # 是不同執行緒，沒排隊會撞成「Port is in use」。所有碰 bus 的呼叫都要先拿這把鎖。
        self._bus = threading.Lock()
        self._obs, self._obs_t = None, 0.0

    def _set_p_gains(self):
        """LeRobot 的 configure() 把每顆馬達的位置 P 增益寫成 16；承受重力的關節寫回原專題的值
        (config.ARM_P_COEFFICIENT)，不然手臂往前伸時會下垂 2~3°、被當成卡住。
        跟原專題 web_server 一樣：目標先設成目前位置、扭力保持開著(不會跳)，P 在 EEPROM 區要先解鎖。"""
        bus = self.f.bus
        for m, val in config.ARM_P_COEFFICIENT.items():
            try:
                v = int(bus.read("P_Coefficient", m, normalize=False))
                if v == val:
                    print(f"[arm] {m} P 增益 = {v}")
                    continue
                bus.write("Goal_Position", m, int(bus.read("Present_Position", m, normalize=False)), normalize=False)
                bus.write("Lock", m, 0)
                bus.write("P_Coefficient", m, val)
                bus.write("Lock", m, 1)
                print(f"[arm] {m} P 增益 {v} → {int(bus.read('P_Coefficient', m, normalize=False))}")
            except Exception as e:
                print(f"[arm] {m} P 增益寫入失敗：{e}")

    def _io(self, fn, *a, tries=3):
        for k in range(tries):
            try:
                with self._bus:
                    return fn(*a)
            except ConnectionError as e:     # 偶爾一次讀寫失敗(雜訊)：等一下再試
                if k == tries - 1:
                    raise
                time.sleep(0.02)

    def observe(self, max_age=0.03):
        # 30ms 內重複讀就用同一筆，減少 bus 流量(即時畫面每一幀都會讀)
        if self._obs is not None and time.monotonic() - self._obs_t < max_age:
            return self._obs
        obs = self._io(self.f.get_observation)
        self._obs, self._obs_t = obs, time.monotonic()
        return obs

    def act(self, action):
        self._io(self.f.send_action, action)
        self._obs = None                      # 送了指令之後要重新讀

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
            return int(self._io(lambda: self.f.bus.read("Present_Load", "gripper", normalize=False)))
        except Exception:
            return None

    def torque(self, on):
        self._io(self.f.bus.enable_torque if on else self.f.bus.disable_torque)

    def close(self):
        with self._bus:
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


# USB 轉串列晶片：SO-101 的驅動板常見 CH340/CH343(廠商 1a86)、FTDI、CP210x
ARM_USB_HINTS = ("1a86", "ch34", "single_serial", "ftdi", "ft232", "cp210", "feetech")


def _windows_ports():
    """Windows 的 COM port，只留 USB 的(有 VID)：藍牙的虛擬 COM port 不是手臂，去開它還會卡很久。"""
    try:
        from serial.tools import list_ports
    except ImportError:          # pyserial 跟著 lerobot 一起裝；只練習視覺的環境可能沒有
        return []
    ports = [p for p in list_ports.comports() if p.vid is not None]

    def rank(p):
        text = f"{p.vid:04x} {p.description} {p.manufacturer}".lower()
        return (0 if any(h in text for h in ARM_USB_HINTS) else 1, p.device)
    return [p.device for p in sorted(ports, key=rank)]


def arm_port_candidates():
    """手臂串列埠的候選清單(依優先順序)。SO101_PORT 有設就只用它。"""
    if config.SERIAL_PORT:
        return [config.SERIAL_PORT]
    if sys.platform == "win32":
        return _windows_ports()
    import glob
    import os
    seen, out = set(), []
    by_id = sorted(glob.glob("/dev/serial/by-id/*"),
                   key=lambda p: 0 if any(h in p.lower() for h in ARM_USB_HINTS) else 1)
    for p in by_id + sorted(glob.glob("/dev/ttyACM*")) + sorted(glob.glob("/dev/ttyUSB*")):
        real = os.path.realpath(p)
        if real not in seen:
            seen.add(real)
            out.append(real)
    return out


def connect(no_arm=False, log=print):
    if no_arm:
        log("[arm] --no-arm：使用假手臂")
        return FakeRobot()
    cands = arm_port_candidates()
    if not cands:
        log("[arm] 找不到任何 USB 串列埠(手臂 USB 有接嗎？)，改用假手臂")
        return FakeRobot()
    errs = []
    for port in cands:            # 一個一個試：LeRobot 連線時會跟 6 顆馬達握手，接錯的裝置會失敗
        try:
            r = RealRobot(port)
            log(f"[arm] 已連線 {port}" + ("" if config.SERIAL_PORT else "(自動偵測)"))
            return r
        except Exception as e:
            errs.append(f"{port}：{e}")
    log("[arm] 連不上手臂(" + "；".join(errs) + ")，改用假手臂")
    return FakeRobot()
