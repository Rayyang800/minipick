"""小工具：剛體變換。慣例寫死在這裡，全專案共用。

(R, t) 表示 P_to = R @ P_from + t。
- camera_to_tag = (R_ct, t_ct)：P_cam  = R_ct @ P_tag + t_ct   (AprilTag pose 的標準定義)
- tag_to_base   = (R_tb, t_tb)：P_base = R_tb @ P_tag + t_tb   (校正結果)
桌面 tag 的 z 軸指「進」桌面(AprilTag 慣例)，所以 R_tb[:, 2] 大約是 (0, 0, -1)。
"""
from __future__ import annotations

import numpy as np


def rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def axis_angle(axis, a):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def T_from(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, float).ravel()
    return T


def compose(R1, t1, R2, t2):
    """(R1,t1) ∘ (R2,t2)：先套 2 再套 1。"""
    return R1 @ R2, R1 @ np.asarray(t2) + np.asarray(t1)


def invert(R, t):
    return R.T, -R.T @ np.asarray(t)


def camera_to_base(p_cam, camera_to_tag, tag_to_base):
    """相機座標的點 (N,3) 或 (3,) → 底座座標。"""
    R_ct, t_ct = camera_to_tag
    R_tb, t_tb = tag_to_base
    p = np.atleast_2d(np.asarray(p_cam, float))
    p_tag = (p - t_ct) @ R_ct            # = R_ct.T @ (p - t)
    out = p_tag @ R_tb.T + t_tb
    return out if np.ndim(p_cam) > 1 else out[0]


def base_to_camera(p_base, camera_to_tag, tag_to_base):
    R_ct, t_ct = camera_to_tag
    R_tb, t_tb = tag_to_base
    p = np.atleast_2d(np.asarray(p_base, float))
    p_tag = (p - t_tb) @ R_tb
    out = p_tag @ R_ct.T + t_ct
    return out if np.ndim(p_base) > 1 else out[0]


def project(p_cam, K):
    """相機座標 (N,3) → 像素 (N,2)。K = dict(fx, fy, cx, cy)。"""
    p = np.atleast_2d(p_cam)
    z = np.maximum(p[:, 2], 1e-6)
    return np.stack([K["fx"] * p[:, 0] / z + K["cx"], K["fy"] * p[:, 1] / z + K["cy"]], 1)


def table_height_at(x, y, tag_to_base):
    """底座座標 (x, y) 處的桌面高度：桌面 = 校正出來的 tag 平面(會有 1~3° 傾斜，全系統都用這個)。"""
    R, t = tag_to_base
    n = np.asarray(R)[:, 2]
    t = np.asarray(t).ravel()
    return t[2] - (n[0] * (np.asarray(x) - t[0]) + n[1] * (np.asarray(y) - t[1])) / n[2]


def rot_angle_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))
