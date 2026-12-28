"""USB webcam：開相機、拍一張、去畸變。內參用 ChArUco 校正(見 calib/intrinsics.py)。"""
from __future__ import annotations

import glob
import sys
import threading
import time

import cv2
import numpy as np

from . import config
from .calib import store


IS_WINDOWS = sys.platform == "win32"
# Windows 用 DirectShow：編號跟 list_webcams 列出來的一致，也支援對焦控制
CAPTURE_API = cv2.CAP_DSHOW if IS_WINDOWS else cv2.CAP_V4L2


def list_webcams():
    """[(裝置, 名字)]。裝置在 Linux 是 "/dev/videoN"，在 Windows 是 DirectShow 編號(int)。

    Linux 只列真的能拍照的節點(每台 USB 相機的 index 0；index 1 是 metadata)。
    """
    if IS_WINDOWS:
        from cv2_enumerate_cameras import enumerate_cameras
        return [(int(c.index), c.name) for c in enumerate_cameras(cv2.CAP_DSHOW)]
    out = []
    for d in sorted(glob.glob("/sys/class/video4linux/video*"), key=lambda p: int(p.rsplit("video", 1)[1])):
        try:
            name = open(f"{d}/name").read().strip()
            idx = int(open(f"{d}/index").read().strip() or 0)
        except OSError:
            continue
        if idx == 0:
            out.append(("/dev/" + d.rsplit("/", 1)[1], name))
    return out


def parse_device(spec):
    """使用者填的相機 → 裝置：Linux 的 "/dev/video2" 或 "2"、Windows 的 "2"。是名稱片段就回 None。"""
    if spec.isdecimal():
        return int(spec) if IS_WINDOWS else f"/dev/video{spec}"
    return spec if spec.startswith("/dev/") and not IS_WINDOWS else None


def open_capture(device, size):
    """開相機並設成 MJPG + 指定解析度(USB 頻寬不夠用未壓縮格式跑 1080p)。"""
    cap = cv2.VideoCapture(device, CAPTURE_API)
    steps = [(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")),
             (cv2.CAP_PROP_FRAME_WIDTH, size[0]), (cv2.CAP_PROP_FRAME_HEIGHT, size[1])]
    if IS_WINDOWS:               # DirectShow 改解析度時會把格式換回 YUY2，所以 MJPG 要最後設
        steps.append(steps.pop(0))
    for prop, value in steps:
        cap.set(prop, value)
    return cap


def webcam_candidates():
    """依優先順序排好的相機清單。

    1. MINIPICK_WEBCAM=/dev/videoN(Linux)或編號 → 只用它
    2. MINIPICK_WEBCAM=名稱片段 → 名字含它的
    3. 自動：內參檔記錄的相機名(例如 PW310P) > 外接相機 > 筆電內建鏡頭 > 虛擬相機
    """
    dev = parse_device(config.WEBCAM)
    if dev is not None:
        return [(dev, dict(list_webcams()).get(dev, str(dev)))]
    cams = list_webcams()
    if config.WEBCAM:
        return [c for c in cams if config.WEBCAM.lower() in c[1].lower()]
    want = (store.intrinsics_camera_name() or "").lower()

    def rank(c):
        n = c[1].lower()
        kind = (2 if any(w in n for w in config.VIRTUAL_CAMERA_WORDS)
                else 1 if any(w in n for w in config.BUILTIN_CAMERA_WORDS) else 0)
        return (0 if want and want in n else 1, kind)
    return sorted(cams, key=rank)


def open_webcam(log=print):
    """照 webcam_candidates 的順序一台一台試，第一台真的讀得到畫面的就用。"""
    cands = webcam_candidates()
    if not cands:
        raise RuntimeError("找不到 webcam" + (f"(MINIPICK_WEBCAM={config.WEBCAM})" if config.WEBCAM else ""))
    errs = []
    for dev, name in cands:
        try:
            cam = Webcam(dev)
            cam.read(timeout=3.0)
            log(f"[相機] 使用 {dev}({name})" + ("" if config.WEBCAM else "，自動偵測"))
            cam.device, cam.name = dev, name
            want = store.intrinsics_camera_name()
            f = store.intrinsics_focus()
            if f is not None and (not want or want.lower() in name.lower()) and cam.lock_focus(f) is not None:
                log(f"[相機] 焦距鎖在內參校正時的 {f:g}(自動對焦一變，內參就不準)")
            return cam
        except Exception as e:
            errs.append(f"{dev}({name})：{e}")
            try:
                cam.close()
            except Exception:
                pass
    raise RuntimeError("相機都打不開：" + "；".join(errs))


def find_webcam():
    c = webcam_candidates()
    return c[0][0] if c else 0


class Webcam:
    """背景執行緒一直讀最新的畫面(USB webcam 會累積舊畫面，直接 read() 拿到的可能是 1 秒前的)。"""

    def __init__(self, device=None, size=config.WEBCAM_SIZE):
        self.cap = open_capture(device if device is not None else find_webcam(), size)
        if not self.cap.isOpened():
            raise RuntimeError("打不開 webcam(用 MINIPICK_WEBCAM 指定：Linux 填 /dev/videoN，Windows 填編號)")
        self.frame, self.t = None, 0.0
        self._stop = False
        self._lock = threading.Lock()          # 讀畫面和改對焦不要同時打驅動
        # 對焦：不支援對焦控制的相機(很多定焦 webcam)set 會回 False，之後就都不動它
        self.focus_ok = bool(self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 1))
        self.focus_locked, self.focus_value = False, None
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self._stop:
            with self._lock:
                ok, f = self.cap.read()
            if ok:
                self.frame, self.t = f, time.time()
            else:
                time.sleep(0.01)

    def lock_focus(self, value=None):
        """關掉自動對焦。value=None 鎖在目前的焦距。回傳鎖定的值；相機不支援回 None。"""
        if not self.focus_ok:
            return None
        with self._lock:
            v = float(self.cap.get(cv2.CAP_PROP_FOCUS)) if value is None else float(value)
            self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
            self.cap.set(cv2.CAP_PROP_FOCUS, v)
        self.focus_locked, self.focus_value = True, v
        return v

    def auto_focus(self):
        if self.focus_ok:
            with self._lock:
                self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
        self.focus_locked, self.focus_value = False, None

    def focus_state(self):
        return {"supported": self.focus_ok, "locked": self.focus_locked, "value": self.focus_value}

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
