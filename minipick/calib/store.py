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
import os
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


def intrinsics_camera_name(calib_dir=None):
    """內參檔裡記錄的相機名稱(原專題的 yaml 有 camera: PW310P)；沒有就回傳 None。"""
    p = path("camera_intrinsics.yaml", calib_dir)
    if not p.is_file():
        return None
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("camera:"):
            return line.split(":", 1)[1].strip().strip('"') or None
    return None


def intrinsics_focus(calib_dir=None):
    """內參校正時鎖定的焦距(沒記錄回 None)。開相機時鎖回這個值，內參才對得上。"""
    import cv2
    p = path("camera_intrinsics.yaml", calib_dir)
    if not p.is_file():
        return None
    fs = cv2.FileStorage(str(p), cv2.FILE_STORAGE_READ)
    n = fs.getNode("focus")
    v = None if n.empty() else float(n.real())
    fs.release()
    return v


def save_intrinsics(K, dist, size, rms, calib_dir=None, camera_name=None, focus=None):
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
    if camera_name:          # 之後自動找相機時，優先找同一台
        fs.write("camera", str(camera_name))
    if focus is not None:    # 開相機時鎖回這個焦距
        fs.write("focus", float(focus))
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


# 「直接用原專題的資料」只帶這三樣：跟桌面、tag 怎麼擺無關，只跟這台手臂 / 相機 / 夾爪本身有關。
# 桌面 tag ↔ 底座、關節零點、碰桌面、ROI 都跟現場擺設有關，一律要自己重做。
ORIGINAL_FILES = {
    # minipick 的檔名            原專題裡的位置(--use-original <原專題資料夾> 時用；沒給資料夾就用 repo 內附的 samples/calibration)
    "camera_intrinsics.yaml": "config/camera_intrinsics_webcam_pw310p.yaml",
    "gripper_gap_table.json": "armcontroller/so101_control/calibration/gripper_gap_table.json",
    "saved_poses.json": "armcontroller/so101_control/calibration/saved_poses.json",
    "joint_offsets.json": "armcontroller/so101_control/calibration/joint_offsets.json",
    "ee_tag_offset.json": "armcontroller/so101_control/calibration/ee_tag_offset.json",
    "tag_to_base.json": "armcontroller/so101_control/calibration/tag_to_base.json",
    "table_touch.json": "armcontroller/so101_control/calibration/table_touch.json",
    "table_roi.json": "armcontroller/so101_control/calibration/table_roi.json",
}
SAMPLE_MOTOR_FILE = "motor/main_follower.json"    # samples/calibration 底下：原專題那隻手臂的 LeRobot 馬達校正


def motor_calib_file(robot_id=None):
    """LeRobot 馬達校正檔(手臂連線時 LeRobot 自己會讀)；找不到回傳 None。"""
    rid = robot_id or config.ROBOT_ID
    root = Path(os.environ.get("HF_LEROBOT_CALIBRATION",
                               Path.home() / ".cache" / "huggingface" / "lerobot" / "calibration"))
    for sub in ("robots/so_follower", "robots/so101_follower"):
        p = root / sub / f"{rid}.json"
        if p.is_file():
            return p
    return None


def motor_calib_dest(robot_id=None):
    root = Path(os.environ.get("HF_LEROBOT_CALIBRATION",
                               Path.home() / ".cache" / "huggingface" / "lerobot" / "calibration"))
    return root / "robots" / "so_follower" / f"{robot_id or config.ROBOT_ID}.json"


def use_original(src=None, calib_dir=None, log=print, motors=True, force=False):
    """整套換成原專題的校正：內參、夾爪開口表、初始 / 放置姿態、關節零點、夾爪 tag 安裝位置、
    桌面 tag → 底座、碰桌面、ROI，外加(motors=True)LeRobot 馬達校正。

    src：原專題資料夾(只讀不寫)；沒給就用 repo 內附的 samples/calibration(跟原專題同一份)，
    所以只要 clone 這個 repo 的人都能直接用。工作資料夾裡原本的檔案會先備份成 .bak。

    每次啟動都加 --use-original 也沒關係：記錄上次匯入的內容(.original_import.json)，
    匯入後你在 minipick 裡重做過的(例如快捷校正改了 tag_to_base)會保留；force=True 才全部蓋回原專題的。
    """
    import hashlib
    sha = lambda p: hashlib.sha1(p.read_bytes()).hexdigest()
    mark_f = Path(calib_dir or config.CALIB_DIR) / ".original_import.json"
    mark = json.loads(mark_f.read_text(encoding="utf-8")) if mark_f.is_file() else {}
    d = Path(calib_dir or config.CALIB_DIR)
    d.mkdir(parents=True, exist_ok=True)
    src = Path(src).expanduser() if src else None
    sample_dir = config.REPO_DIR / "samples" / "calibration"
    done = []
    for name, rel in ORIGINAL_FILES.items():
        f = (src / rel) if src else (sample_dir / name)
        if not f.is_file():
            log(f"[原專題] 找不到 {f}，{name} 保留原本的")
            continue
        dst = d / name
        if dst.is_file():
            if dst.read_bytes() == f.read_bytes():
                mark[name] = sha(dst)
                done.append(name)
                continue
            if not force and name in mark and mark[name] != sha(dst):
                log(f"[原專題] {name}：你在 minipick 裡重做過，保留你的(要蓋回原專題的：加 --force-original)")
                continue
            shutil.copy2(dst, dst.with_suffix(dst.suffix + ".bak"))
        shutil.copy2(f, dst)
        mark[name] = sha(dst)
        done.append(name)
        log(f"[原專題] {name} ← {f}")
    mark_f.write_text(json.dumps(mark, indent=2), encoding="utf-8")
    # 馬達校正：原專題本來就是用 LeRobot 的那一份；用 repo 內附的時候才需要裝進去
    cur = motor_calib_file()
    if motors and src is None and (sample_dir / SAMPLE_MOTOR_FILE).is_file():
        f, dst = sample_dir / SAMPLE_MOTOR_FILE, motor_calib_dest()
        if cur is not None and cur.read_bytes() == f.read_bytes():
            log(f"[原專題] 馬達校正：{cur} 已經是原專題那份")
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.is_file():
                bak = dst.with_name(dst.name + time.strftime(".bak_%Y%m%d_%H%M%S"))
                shutil.copy2(dst, bak)
                log(f"[原專題] 你原本的馬達校正備份到 {bak}")
            shutil.copy2(f, dst)
            log(f"[原專題] 馬達校正 ← {f}")
            log("[原專題] ⚠ 小提醒：馬達校正是原專題「那一隻」手臂量的。你的手臂不是同一隻的話，關節角度會偏掉"
                "(偏很多時會撞到)。第一次連線後先到手臂分頁看角度合不合理、慢慢動；不對就跑 lerobot-calibrate 重做。")
    elif cur:
        log(f"[原專題] 馬達校正：LeRobot 會用 {cur}(id = {config.ROBOT_ID})")
    else:
        log(f"[原專題] 找不到馬達校正檔(id = {config.ROBOT_ID})，第一次連手臂時 LeRobot 會帶你做")
    K, _ = intrinsics(d)
    if K and (K["image_width"], K["image_height"]) != tuple(config.WEBCAM_SIZE):
        log(f"[原專題] 注意：內參是 {K['image_width']}×{K['image_height']}，但相機設定是 "
            f"{config.WEBCAM_SIZE[0]}×{config.WEBCAM_SIZE[1]}")
    log("[原專題] 桌面 tag → 底座(tag_to_base)是照原專題 tag 的擺法：開起來先看即時畫面的綠色骨架有沒有跟手臂重疊，"
        "對不上(tag 被移過 / 轉過)就到校正分頁做一次「快捷校正」(只改這一個檔，其他沿用)")
    return done


def install_samples(calib_dir=None, force=False):
    """把 samples/calibration 複製到工作資料夾(離線 demo 用)。"""
    d = Path(calib_dir or config.CALIB_DIR)
    d.mkdir(parents=True, exist_ok=True)
    for f in (config.REPO_DIR / "samples" / "calibration").iterdir():
        if f.is_file() and (force or not (d / f.name).exists()):
            shutil.copy2(f, d / f.name)
    return d
