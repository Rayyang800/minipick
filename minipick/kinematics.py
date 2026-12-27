"""SO-101 運動學：直接讀 URDF，用 numpy 算 FK，用 scipy 解 IK。

原專題用 LeRobot 的 RobotKinematics(底層 placo)。這裡自己寫一份，好處是：
- 不需要額外的 C++ 套件，誰都看得懂每一步在做什麼；
- 方便加上「關節零點修正」和「碰桌面(手指長度)修正」兩層包裝。

角度一律用「度」，外面看到的都是「馬達角度」；零點修正 δ 只在這一層內部加上去。
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from . import config
from .geometry import T_from, axis_angle, rpy_matrix

END_FRAME = "gripper_frame_link"


class URDFChain:
    """base_link → gripper_frame_link 的串列鏈。"""

    def __init__(self, urdf_path=config.URDF_PATH, end=END_FRAME):
        root = ET.parse(str(urdf_path)).getroot()
        joints = {}
        for j in root.findall("joint"):
            o = j.find("origin")
            xyz = [float(v) for v in o.get("xyz", "0 0 0").split()] if o is not None else [0, 0, 0]
            rpy = [float(v) for v in o.get("rpy", "0 0 0").split()] if o is not None else [0, 0, 0]
            ax = j.find("axis")
            axis = [float(v) for v in ax.get("xyz").split()] if ax is not None else [0, 0, 1]
            lim = j.find("limit")
            joints[j.find("child").get("link")] = dict(
                name=j.get("name"), type=j.get("type"), parent=j.find("parent").get("link"),
                child=j.find("child").get("link"),
                origin=T_from(rpy_matrix(*rpy), xyz), axis=np.array(axis),
                lower=float(lim.get("lower")) if lim is not None else None,
                upper=float(lim.get("upper")) if lim is not None else None)
        self.all_joints = joints
        chain, link = [], end
        while link in joints:
            chain.append(joints[link])
            link = joints[link]["parent"]
        self.chain = chain[::-1]
        self.joint_names = [j["name"] for j in self.chain if j["type"] == "revolute"]
        assert self.joint_names == config.ARM_JOINTS, self.joint_names

    def frames(self, q_deg):
        """每個關節之後的座標系(4x4 列表)，最後一個是 gripper_frame_link。"""
        q = np.radians(np.asarray(q_deg, float))
        T = np.eye(4)
        out, k = [], 0
        for j in self.chain:
            T = T @ j["origin"]
            if j["type"] == "revolute":
                R = np.eye(4)
                R[:3, :3] = axis_angle(j["axis"], q[k])
                T = T @ R
                k += 1
            out.append(T.copy())
        return out

    def fk(self, q_deg):
        return self.frames(q_deg)[-1]


class ArmModel:
    """FK / IK，含兩層校正：
    1. 關節零點修正 δ(webcam 運動學校正解出來)：實際角度 = 馬達角度 + δ
    2. 手指長度修正 e(碰桌面校正)：沿夾爪 z 軸把末端座標系移動 e(e < 0 = 手指比模型短)
    """

    def __init__(self, offsets_deg=None, touch_plane=None):
        self.chain = URDFChain()
        self.offsets = np.zeros(5) if offsets_deg is None else np.asarray(offsets_deg, float)
        self.touch_plane = touch_plane      # (a, b, c)：e(x, y) = a + b·x + c·y
        self._seeds = None
        self._mesh = None

    # ---- 校正檔 ----
    @classmethod
    def from_calibration(cls, calib_dir=None):
        d = Path(calib_dir or config.CALIB_DIR)
        offs = np.zeros(5)
        p = d / "joint_offsets.json"
        if p.is_file():
            o = json.loads(p.read_text(encoding="utf-8"))["offsets_deg"]
            offs = np.array([o.get(j, 0.0) for j in config.ARM_JOINTS])
        plane = None
        p = d / "table_touch.json"
        if p.is_file():
            plane = json.loads(p.read_text(encoding="utf-8")).get("plane")
        return cls(offs, plane)

    def touch_e(self, xy):
        if self.touch_plane is None:
            return 0.0
        a, b, c = self.touch_plane
        return float(a + b * xy[0] + c * xy[1])

    # ---- FK ----
    def fk_raw(self, q_motor):
        return self.chain.fk(np.asarray(q_motor, float)[:5] + self.offsets)

    def fk(self, q_motor):
        """夾爪座標系(含手指長度修正)。原點 = 固定夾爪內側面，+z = 接近方向。"""
        T = self.fk_raw(q_motor)
        e = self.touch_e(T[:2, 3])
        if e:
            T = T.copy()
            T[:3, 3] += T[:3, 2] * e
        return T

    def frames(self, q_motor):
        return self.chain.frames(np.asarray(q_motor, float)[:5] + self.offsets)

    def fingertip(self, q_motor):
        T = self.fk(q_motor)
        return T[:3, 3] + T[:3, 2] * config.GRIPPER_FINGERTIP_REACH_M

    # ---- IK ----
    def _seed_table(self):
        if self._seeds is None:
            qs = []
            for pan in range(-90, 91, 15):
                for lift in range(-100, 101, 12):
                    for elb in range(-90, 91, 12):
                        for wf in range(-95, 96, 15):
                            qs.append((pan, lift, elb, wf, 0.0))
            qs = np.array(qs, float)
            pos = np.array([self.chain.fk(q + self.offsets)[:3, 3] for q in qs])
            self._seeds = (qs, pos)
        return self._seeds

    def ik(self, pos, approach=None, jaw=None, q_seed=None, w_rot=0.05, bounds=None, n_seeds=6, local=False):
        """解「夾爪原點到 pos、z 軸朝 approach、x 軸朝 jaw」。approach / jaw 可省略。
        回傳 (q_motor, 位置誤差 m, 方向誤差 deg)。多起點：起始姿態表找最近的幾個 + q_seed。
        local=True：只從 q_seed 出發(沿路徑一小步一小步解，保證不跳到另一組解)。"""
        pos = np.asarray(pos, float)
        lo = np.array([-110, -105, -100, -100, -175.0])
        hi = np.array([110, 105, 100, 100, 175.0])
        if bounds is not None:
            lo, hi = np.array(bounds[0], float), np.array(bounds[1], float)

        def res(q):
            T = self.fk(q)
            r = list(T[:3, 3] - pos)
            if approach is not None:
                r += list((T[:3, 2] - approach) * w_rot)
            if jaw is not None:
                r += list((T[:3, 0] - jaw) * w_rot * 0.5)
            return r

        if local and q_seed is not None:
            seeds = [np.asarray(q_seed, float)[:5]]
        else:
            qs, ps = self._seed_table()
            idx = np.argsort(np.linalg.norm(ps - pos, axis=1))[:n_seeds]
            seeds = [qs[i] - self.offsets for i in idx]
            if q_seed is not None:
                seeds.insert(0, np.asarray(q_seed, float)[:5])
        best = None
        for s in seeds:
            s = np.clip(s, lo + 1e-3, hi - 1e-3)
            if jaw is not None and approach is not None and not local:
                # wrist_roll 先粗搜一次，避免卡在 180° 的另一邊
                cand = [s.copy() for _ in range(4)]
                for k, r0 in enumerate((-135, -45, 45, 135)):
                    cand[k][4] = r0
            else:
                cand = [s]
            for c in cand:
                r = least_squares(res, c, bounds=(lo, hi), method="trf", max_nfev=200)
                T = self.fk(r.x)
                pe = float(np.linalg.norm(T[:3, 3] - pos))
                ae = 0.0 if approach is None else float(np.degrees(np.arccos(np.clip(T[:3, 2] @ approach, -1, 1))))
                score = pe + ae * 0.0005
                if best is None or score < best[3]:
                    best = (r.x, pe, ae, score)
        return best[0], best[1], best[2]

    # ---- 每個連桿的座標系(表面點、網頁 3D 預覽共用) ----
    def link_frames(self, q_motor, gripper_pct=0.0):
        """{連桿名: 4x4(底座座標)}，含活動爪。"""
        frames = {"base_link": np.eye(4)}
        for j, T in zip(self.chain.chain, self.frames(q_motor)):
            frames[j["child"]] = T
        jaw = self.chain.all_joints.get("moving_jaw_so101_v1_link")
        if jaw is not None and "gripper_link" in frames:
            R = np.eye(4)
            R[:3, :3] = axis_angle(jaw["axis"], np.radians(gripper_pct))
            frames["moving_jaw_so101_v1_link"] = frames["gripper_link"] @ jaw["origin"] @ R
        return frames

    # ---- 手臂表面點(扣掉手臂、深度錨點用) ----
    def surface_points(self, q_motor, gripper_pct=0.0, skip=()):
        """URDF 網格的表面點(assets/arm_points.npz，tools/build_arm_points.py 產生)用 FK 轉到底座座標。"""
        if self._mesh is None:
            self._mesh = dict(np.load(config.PKG_DIR / "assets" / "arm_points.npz"))
        frames = self.link_frames(q_motor, gripper_pct)
        out = []
        for name, P in self._mesh.items():
            if name in frames and name not in skip:
                T = frames[name]
                out.append(P.astype(float) @ T[:3, :3].T + T[:3, 3])
        return np.vstack(out)

    def skeleton(self, q_motor):
        F = self.frames(q_motor)
        tip = self.fk(q_motor)
        return np.array([[0, 0, 0]] + [T[:3, 3] for T in F] +
                        [tip[:3, 3] + tip[:3, 2] * config.GRIPPER_FINGERTIP_REACH_M])


def pan_angle_for(xy):
    """物體 (x, y) 需要的 shoulder_pan(度)。注意：正值 = 轉向 -y，轉軸不在原點。"""
    return float(-np.degrees(np.arctan2(xy[1] - config.PAN_AXIS_XY[1], xy[0] - config.PAN_AXIS_XY[0])))


def reach_of(xy):
    return float(np.hypot(xy[0] - config.PAN_AXIS_XY[0], xy[1] - config.PAN_AXIS_XY[1]))
