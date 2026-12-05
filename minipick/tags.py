"""AprilTag 偵測：只接受 id 0(8cm)當桌面 tag。看不到就回傳 None，絕不拿夾爪 tag(id 1，2cm)代替。"""
from __future__ import annotations

import numpy as np

from . import config


def detect_table_tag(gray, K):
    """回傳 (R_ct, t_ct, corners_px) 或 None。P_cam = R_ct @ P_tag + t_ct。"""
    from pupil_apriltags import Detector
    det = Detector(families=config.TAG_FAMILY, nthreads=4, quad_decimate=1.0, decode_sharpening=0.25)
    ds = det.detect(gray, estimate_tag_pose=True, camera_params=[K["fx"], K["fy"], K["cx"], K["cy"]],
                    tag_size=config.TABLE_TAG_SIZE_M)
    table = [d for d in ds if d.tag_id == config.TABLE_TAG_ID]
    if not table:
        return None
    b = max(table, key=lambda d: d.decision_margin)
    return np.asarray(b.pose_R, float), np.asarray(b.pose_t, float).ravel(), np.asarray(b.corners, float)


def detect_both(gray, K):
    """桌面 tag 與夾爪 tag 一起偵測(校正用)。回傳 {"table": pose, "ee": pose}，看不到的是 None。
    pose = {"R", "t", "corners", "size", "margin"}。兩張 tag 尺寸不同，要分開算 pose。"""
    from pupil_apriltags import Detector
    det = Detector(families=config.TAG_FAMILY, nthreads=4, quad_decimate=1.0, decode_sharpening=0.25)
    cam = [K["fx"], K["fy"], K["cx"], K["cy"]]
    out = {"table": None, "ee": None}
    for key, tid, size in (("table", config.TABLE_TAG_ID, config.TABLE_TAG_SIZE_M),
                           ("ee", config.EE_TAG_ID, config.EE_TAG_SIZE_M)):
        ds = [d for d in det.detect(gray, estimate_tag_pose=True, camera_params=cam, tag_size=size) if d.tag_id == tid]
        if ds:
            b = max(ds, key=lambda d: d.decision_margin)
            out[key] = {"R": np.asarray(b.pose_R, float), "t": np.asarray(b.pose_t, float).ravel(),
                        "corners": np.asarray(b.corners, float), "size": size, "margin": float(b.decision_margin)}
    return out
