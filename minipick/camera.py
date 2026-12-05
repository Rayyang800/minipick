"""USB webcam：開相機、拍一張、去畸變。內參用 ChArUco 校正(見 calib/intrinsics.py)。"""
from __future__ import annotations

import glob
import threading
import time

import cv2
import numpy as np

from . import config
from .calib import store


def find_webcam():
    if config.WEBCAM.startswith("/dev/"):
        return config.WEBCAM
    for dev in sorted(glob.glob("/dev/v4l/by-id/*-video-index0")):
        if not config.WEBCAM or config.WEBCAM.lower() in dev.lower():
            return dev
    return 0


class Webcam:
    """背景執行緒一直讀最新的畫面(USB webcam 會累積舊畫面，直接 read() 拿到的可能是 1 秒前的)。"""

    def __init__(self, device=None, size=config.WEBCAM_SIZE):
        self.cap = cv2.VideoCapture(device if device is not None else find_webcam(), cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        if not self.cap.isOpened():
            raise RuntimeError("打不開 webcam(設定 MINIPICK_WEBCAM=/dev/videoN 指定)")
        self.frame, self.t = None, 0.0
        self._stop = False
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self._stop:
            ok, f = self.cap.read()
            if ok:
                self.frame, self.t = f, time.time()

    def read(self, fresh_after=None, timeout=3.0):
        """回傳 BGR。fresh_after：要拿這個時間之後的畫面(手臂剛動完時用)。"""
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.frame is not None and (fresh_after is None or self.t > fresh_after):
                return self.frame.copy()
            time.sleep(0.01)
        raise RuntimeError("webcam 沒有畫面")

    def close(self):
        self._stop = True
        time.sleep(0.05)
        self.cap.release()


class Undistorter:
    def __init__(self, calib_dir=None):
        self.K, self.dist = store.intrinsics(calib_dir)
        self._maps = None

    @property
    def ok(self):
        return self.K is not None

    def __call__(self, bgr):
        """去畸變，K 不變(跟原專題一樣：去畸變後沿用原本的 K)。"""
        if not self.ok:
            return bgr
        h, w = bgr.shape[:2]
        if self._maps is None or self._maps[2] != (w, h):
            M = np.array([[self.K["fx"], 0, self.K["cx"]], [0, self.K["fy"], self.K["cy"]], [0, 0, 1]])
            m1, m2 = cv2.initUndistortRectifyMap(M, self.dist, None, M, (w, h), cv2.CV_16SC2)
            self._maps = (m1, m2, (w, h))
        return cv2.remap(bgr, self._maps[0], self._maps[1], cv2.INTER_LINEAR)
