"""相機內參校正(ChArUco 板)。跟原專題 ~/camcali/charuco_calib.py 同一組板子參數。

為什麼要做：AprilTag 的 3D 姿態、深度的反投影全部用到 fx, fy, cx, cy；鏡頭畸變不去掉，畫面邊緣的直線會彎，
tag 姿態跟桌面平面就會歪。每台 webcam 只要做一次(換解析度要重做)。
流程：板子印在 A4(100% 不縮放)，用不同距離、角度拍 15~25 張，讓板子出現在畫面各個角落。
"""
from __future__ import annotations

import cv2
import numpy as np

from .. import config


def board():
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, config.CHARUCO_DICT))
    b = cv2.aruco.CharucoBoard(config.CHARUCO_SQUARES, config.CHARUCO_SQUARE_M, config.CHARUCO_MARKER_M, d)
    b.setLegacyPattern(config.CHARUCO_LEGACY)
    return b


def detector(b=None):
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.CharucoDetector(b or board(), cv2.aruco.CharucoParameters(), p)


def board_image(dpi=600):
    """A4 可列印的板子影像。"""
    sx, sy = config.CHARUCO_SQUARES
    px_per_m = dpi / 0.0254
    w, h = int(sx * config.CHARUCO_SQUARE_M * px_per_m), int(sy * config.CHARUCO_SQUARE_M * px_per_m)
    img = board().generateImage((w, h), marginSize=0)
    a4 = np.full((int(0.297 * px_per_m), int(0.210 * px_per_m)), 255, np.uint8)
    if w > a4.shape[1]:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    y0, x0 = (a4.shape[0] - img.shape[0]) // 2, (a4.shape[1] - img.shape[1]) // 2
    a4[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    return a4


def detect(gray, det=None):
    """回傳 (角點, id, 畫了標記的預覽 BGR)；角點 < 6 個回傳 (None, None, 預覽)。"""
    cc, ci, mc, mi = (det or detector()).detectBoard(gray)
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if mi is not None:
        cv2.aruco.drawDetectedMarkers(vis, mc, mi)
    if ci is None or len(ci) < 6:
        return None, None, vis
    # OpenCV 4 回傳 (N,1,2)/(N,1)，OpenCV 5 回傳 (N,2)/(N,)：統一成舊的形狀
    cc, ci = np.asarray(cc, np.float32).reshape(-1, 1, 2), np.asarray(ci, np.int32).reshape(-1, 1)
    cv2.aruco.drawDetectedCornersCharuco(vis, cc, ci, (0, 255, 0))
    return cc, ci, vis


def calibrate(grays):
    """回傳 dict(K, dist, rms, size, per_view, used, n)。used = 有用到的照片 index(跟 per_view 對齊)。"""
    b, det = board(), detector()
    obj, img, used = [], [], []
    for i, g in enumerate(grays):
        cc, ci, _ = detect(g, det)
        if cc is None:
            continue
        op, ip = b.matchImagePoints(cc, ci)
        if len(op) >= 6:
            obj.append(op)
            img.append(ip)
            used.append(i)
    if len(obj) < 8:
        raise RuntimeError(f"有效照片只有 {len(obj)} 張，至少要 8 張(建議 15~25 張、各種角度)")
    size = grays[0].shape[::-1]
    rms, K, D, _, _, _, _, per_view = cv2.calibrateCameraExtended(obj, img, size, None, None)
    return {"K": K, "dist": D.ravel(), "rms": float(rms), "size": size,
            "per_view": per_view.ravel().tolist(), "used": used, "n": len(obj)}
