"""AprilTag 偵測：只接受 id 0(8cm)當桌面 tag。看不到就回傳 None，絕不拿夾爪 tag(id 1，2cm)代替。"""
from __future__ import annotations

import threading

import numpy as np

from . import config

# pupil_apriltags(C 函式庫)不是執行緒安全的：網頁同時開兩個即時畫面(操作分頁 + ROI 點選)時，
# 兩個執行緒各自建 Detector、同時偵測 / 釋放，會把記憶體寫壞，整個伺服器被
# 「malloc(): mismatching next->prev_size」直接殺掉。全程只建一個，所有偵測排隊用。
_DET_LOCK = threading.Lock()
_DET = None


def _detect(gray, cam, size):
    global _DET
    with _DET_LOCK:
        if _DET is None:
            from pupil_apriltags import Detector
            _DET = Detector(families=config.TAG_FAMILY, nthreads=4, quad_decimate=1.0, decode_sharpening=0.25)
        return _DET.detect(gray, estimate_tag_pose=True, camera_params=cam, tag_size=size)


def proper_rotation(R, tol=0.02):
    """行列式 +1 的正常旋轉。平面 tag 的 PnP 偶爾會解出鏡射解(det = -1)，
    那是結構性的錯，不是雜訊：混進校正資料會讓 scipy 直接丟例外，偵測當下就要擋掉。"""
    R = np.asarray(R, float)
    return abs(np.linalg.det(R) - 1.0) < tol and np.linalg.norm(R @ R.T - np.eye(3)) < tol


def detect_table_tag(gray, K):
    """回傳 (R_ct, t_ct, corners_px) 或 None。P_cam = R_ct @ P_tag + t_ct。"""
    ds = _detect(gray, [K["fx"], K["fy"], K["cx"], K["cy"]], config.TABLE_TAG_SIZE_M)
    table = [d for d in ds if d.tag_id == config.TABLE_TAG_ID and proper_rotation(d.pose_R)]
    if not table:
        return None
    b = max(table, key=lambda d: d.decision_margin)
    return np.asarray(b.pose_R, float), np.asarray(b.pose_t, float).ravel(), np.asarray(b.corners, float)


def detect_both(gray, K):
    """桌面 tag 與夾爪 tag 一起偵測(校正用)。回傳 {"table": pose, "ee": pose}，看不到的是 None。
    pose = {"R", "t", "corners", "size", "margin"}。兩張 tag 尺寸不同，要分開算 pose。
    out["seen"][key]：有解碼到(就算姿態是鏡射解被丟掉)，除錯時分辨「看不到」和「姿態壞掉」。"""
    cam = [K["fx"], K["fy"], K["cx"], K["cy"]]
    out = {"table": None, "ee": None, "seen": {"table": False, "ee": False}}
    for key, tid, size in (("table", config.TABLE_TAG_ID, config.TABLE_TAG_SIZE_M),
                           ("ee", config.EE_TAG_ID, config.EE_TAG_SIZE_M)):
        ds = [d for d in _detect(gray, cam, size) if d.tag_id == tid]
        out["seen"][key] = bool(ds)
        ds = [d for d in ds if proper_rotation(d.pose_R)]
        if ds:
            b = max(ds, key=lambda d: d.decision_margin)
            out[key] = {"R": np.asarray(b.pose_R, float), "t": np.asarray(b.pose_t, float).ravel(),
                        "corners": np.asarray(b.corners, float), "size": size, "margin": float(b.decision_margin)}
    return out
