"""校正檔讀寫。全部是 JSON(內參是 OpenCV YAML)，放在 config.CALIB_DIR。

檔案                    內容                                   哪一步產生
camera_intrinsics.yaml  K + 畸變係數                            內參校正(ChArUco)
gripper_gap_table.json  夾爪 % → 開口(公尺)                     夾爪開口表
tag_to_base.json        桌面 tag → 底座 (R, t)                  webcam 運動學校正 / 快捷校正
joint_offsets.json      關節零點偏移 δ(度)                     webcam 運動學校正
ee_tag_offset.json      夾爪 tag 在夾爪座標系的位置 Y           webcam 運動學校正
table_touch.json        手指長度修正平面 e(x,y)                 碰桌面校正
table_roi.json          夾取範圍(底座座標的矩形)                ROI 設定
saved_poses.json        home / place 姿態                       手臂分頁
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np

from .. import config


def path(name, calib_dir=None):
    return Path(calib_dir or config.CALIB_DIR) / name


def load(name, calib_dir=None, default=None):
    p = path(name, calib_dir)
    if not p.is_file():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def save(name, data, calib_dir=None):
    p = path(name, calib_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.is_file():
        shutil.copy2(p, p.with_suffix(p.suffix + ".bak"))
    data = dict(data)
    data.setdefault("_saved", time.strftime("%Y-%m-%d %H:%M:%S"))
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=_np), encoding="utf-8")
    return p


def _np(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def tag_to_base(calib_dir=None):
    d = load("tag_to_base.json", calib_dir)
    if not d or not d.get("calibrated", True):
        return None
    return np.asarray(d["R"], float), np.asarray(d["t"], float).ravel()


def intrinsics(calib_dir=None):
    """回傳 (K dict, dist ndarray) 或 (None, None)。"""
    import cv2
    p = path("camera_intrinsics.yaml", calib_dir)
    if not p.is_file():
        return None, None
    fs = cv2.FileStorage(str(p), cv2.FILE_STORAGE_READ)
    M = fs.getNode("camera_matrix").mat()
    dist = fs.getNode("distortion_coefficients").mat().ravel()
    W, H = int(fs.getNode("image_width").real()), int(fs.getNode("image_height").real())
    fs.release()
    return {"fx": float(M[0, 0]), "fy": float(M[1, 1]), "cx": float(M[0, 2]), "cy": float(M[1, 2]),
            "image_width": W, "image_height": H}, dist


def save_intrinsics(K, dist, size, rms, calib_dir=None):
    import cv2
    p = path("camera_intrinsics.yaml", calib_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    fs = cv2.FileStorage(str(p), cv2.FILE_STORAGE_WRITE)
    fs.write("image_width", int(size[0]))
    fs.write("image_height", int(size[1]))
    fs.write("camera_matrix", np.asarray(K, float))
    fs.write("distortion_coefficients", np.asarray(dist, float).reshape(1, -1))
    fs.write("rms", float(rms))
    fs.write("legacy_pattern", int(config.CHARUCO_LEGACY))
    fs.release()
    return p


def gripper_table(calib_dir=None):
    d = load("gripper_gap_table.json", calib_dir)
    return np.asarray(d["table"], float) if d else np.array([[0, 0.005], [25, 0.047], [50, 0.089]])


def roi(calib_dir=None):
    return load("table_roi.json", calib_dir, {"enabled": False})


def in_roi(xy, r):
    if not r or not r.get("enabled"):
        return True
    c, s, yaw = np.asarray(r["center_m"]), np.asarray(r["size_m"]), np.radians(r.get("yaw_deg", 0))
    d = np.asarray(xy[:2]) - c
    u = d @ np.array([np.cos(yaw), np.sin(yaw)])
    v = d @ np.array([-np.sin(yaw), np.cos(yaw)])
    return abs(u) <= s[0] / 2 and abs(v) <= s[1] / 2


def roi_corners(r):
    c, s, yaw = np.asarray(r["center_m"]), np.asarray(r["size_m"]), np.radians(r.get("yaw_deg", 0))
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return np.array([c + R @ (np.array([sx, sy]) * s / 2) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def saved_pose(note_or_id, calib_dir=None):
    for p in load("saved_poses.json", calib_dir, {"poses": []})["poses"]:
        if p["id"] == note_or_id or p.get("note") == note_or_id:
            return p
    return None


def install_samples(calib_dir=None, force=False):
    """把 samples/calibration 複製到工作資料夾(離線 demo 用)。"""
    d = Path(calib_dir or config.CALIB_DIR)
    d.mkdir(parents=True, exist_ok=True)
    for f in (config.REPO_DIR / "samples" / "calibration").iterdir():
        if force or not (d / f.name).exists():
            shutil.copy2(f, d / f.name)
    return d
