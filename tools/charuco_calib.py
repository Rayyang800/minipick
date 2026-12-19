#!/usr/bin/env python3
"""webcam 內參校正(ChArUco 板)，命令列版。跟網頁「校正 → A 相機內參」做的是同一件事，多了：
鎖定焦距、每張照片的誤差、即時看去畸變效果。改寫自原專題的 ~/camcali/charuco_calib.py。

板子：11×8 格、每格 15mm、marker 11mm、DICT_4X4_50(跟 minipick/config.py 的 CHARUCO_* 一樣)。

用法(在 repo 根目錄)：
  python tools/charuco_calib.py list                 # 列出電腦上的相機(/dev/videoN 和名字)
  python tools/charuco_calib.py board                # 產生 board.png(A4、600 dpi)，用「實際大小 / 100%」列印
  python tools/charuco_calib.py capture              # 即時預覽：f 鎖焦距、空白鍵存圖、q 離開
  python tools/charuco_calib.py calibrate            # 算內參，直接寫進 workspace/calibration/camera_intrinsics.yaml
  python tools/charuco_calib.py undistort            # 左右對照原圖 / 去畸變，檢查直線有沒有變直

選相機(capture / undistort)：
  不給 --cam = 跟 minipick 一樣自動找(內參記錄的那台 > 外接相機 > 筆電內建鏡頭)
  --cam 2 / --cam /dev/video2 / --cam AVerMedia(名字片段)都可以
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minipick import config                       # noqa: E402
from minipick.calib import store                  # noqa: E402
from minipick.camera import list_webcams, webcam_candidates   # noqa: E402

SQUARES_X, SQUARES_Y = config.CHARUCO_SQUARES
SQUARE_LEN, MARKER_LEN = config.CHARUCO_SQUARE_M, config.CHARUCO_MARKER_M
DICT = getattr(cv2.aruco, config.CHARUCO_DICT)
DEFAULT_DIR = config.HOME / "charuco_images"


def make_board(legacy=config.CHARUCO_LEGACY):
    board = cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y), SQUARE_LEN, MARKER_LEN,
                                   cv2.aruco.getPredefinedDictionary(DICT))
    board.setLegacyPattern(legacy)
    return board


def make_detector(board):
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    cparams = cv2.aruco.CharucoParameters()
    cparams.tryRefineMarkers = True
    return cv2.aruco.CharucoDetector(board, cparams, params)


def pick_camera(spec):
    """--cam 的值 → (/dev/videoN, 名字)。"""
    cams = list_webcams()
    if spec is None:
        c = webcam_candidates()
        if not c:
            sys.exit("找不到任何相機(python tools/charuco_calib.py list 看看)")
        return c[0]
    if spec.isdigit():
        spec = f"/dev/video{spec}"
    if spec.startswith("/dev/"):
        return spec, dict(cams).get(spec, spec)
    hit = [c for c in cams if spec.lower() in c[1].lower()]
    if not hit:
        sys.exit(f"沒有名字含「{spec}」的相機：{cams}")
    return hit[0]


def open_cam(spec, w, h):
    dev, name = pick_camera(spec)
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    if not cap.isOpened():
        sys.exit(f"無法開啟 {dev}")
    print(f"相機 {dev}({name})：{int(cap.get(3))}x{int(cap.get(4))}")
    return cap, name


def cmd_list(a):
    cams = list_webcams()
    if not cams:
        print("沒有找到相機")
    auto = webcam_candidates()
    for dev, name in cams:
        print(f"  {dev:12s} {name}" + ("   ← minipick 自動會選這台" if auto and auto[0][0] == dev else ""))


def cmd_board(a):
    board = make_board(a.legacy)
    dpi = 600
    px_per_m = dpi / 0.0254
    w = int(round(SQUARES_X * SQUARE_LEN * px_per_m))
    h = int(round(SQUARES_Y * SQUARE_LEN * px_per_m))
    img = board.generateImage((w, h), marginSize=0, borderBits=1)
    a4 = np.full((int(0.297 * px_per_m), int(0.210 * px_per_m)), 255, np.uint8)
    if w > a4.shape[1]:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    y0, x0 = (a4.shape[0] - img.shape[0]) // 2, (a4.shape[1] - img.shape[1]) // 2
    a4[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    cv2.imwrite(a.out, a4, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    print(f"已輸出 {a.out}(A4 @ {dpi} dpi，板面 {SQUARES_X * 15}x{SQUARES_Y * 15} mm)")
    print("列印時選「實際大小 / 100%」，印好用尺量一格是不是 15.0 mm；不是的話改 config.py 的 CHARUCO_SQUARE_M / CHARUCO_MARKER_M")


def cmd_capture(a):
    board = make_board(a.legacy)
    det = make_detector(board)
    os.makedirs(a.dir, exist_ok=True)
    n = len(glob.glob(os.path.join(a.dir, "*.png")))
    cap, name = open_cam(a.cam, a.width, a.height)
    Path(a.dir, "camera.txt").write_text(name, encoding="utf-8")      # calibrate 會把相機名寫進內參檔
    af = True
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
    print("先讓板子對焦清楚後按 f 鎖定焦距；空白鍵：存圖   q：離開")
    print("拍 15~25 張：不同距離、不同傾斜角度，板子要輪流出現在畫面四個角落和中間")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cc, ci, mc, mi = det.detectBoard(gray)
        vis = frame.copy()
        if mi is not None:
            cv2.aruco.drawDetectedMarkers(vis, mc, mi)
        k = 0 if ci is None else len(ci)
        if k:
            cv2.aruco.drawDetectedCornersCharuco(vis, cc, ci, (0, 255, 0))
        color = (0, 255, 0) if k >= 20 else (0, 0, 255)
        cv2.putText(vis, f"corners {k}/{(SQUARES_X - 1) * (SQUARES_Y - 1)}  saved {n}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(vis, "AF ON (press f to lock)" if af else "focus LOCKED",
                    (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255) if af else (0, 255, 0), 2)
        cv2.imshow("capture", vis)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("f"):
            af = not af
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 1 if af else 0)
            if af:
                print("自動對焦 ON")
            else:
                fv = cap.get(cv2.CAP_PROP_FOCUS)
                Path(a.dir, "focus.txt").write_text(f"{fv:g}", encoding="utf-8")   # calibrate 會存進內參檔
                print(f"焦距已鎖定 (focus={fv:g})")
            continue
        if key == ord(" "):
            if af:
                print("請先按 f 鎖定焦距再存圖(校正中焦距變了，內參就不準)")
                continue
            if k < 6:
                print("角點太少，未存檔")
                continue
            p = os.path.join(a.dir, f"img_{n:03d}.png")
            cv2.imwrite(p, frame)
            n += 1
            print(f"saved {p} ({k} corners)")
    cap.release()
    cv2.destroyAllWindows()


def detect_all(paths, board):
    det = make_detector(board)
    obj_pts, img_pts, used, size = [], [], [], None
    for p in paths:
        gray = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        size = gray.shape[::-1]
        cc, ci, _, _ = det.detectBoard(gray)
        if ci is None or len(ci) < 6:
            continue
        op, ip = board.matchImagePoints(cc, ci)
        if op is None or len(op) < 6:
            continue
        obj_pts.append(op)
        img_pts.append(ip)
        used.append(p)
    return obj_pts, img_pts, used, size


def cmd_calibrate(a):
    paths = sorted(glob.glob(os.path.join(a.dir, "*.png")) + glob.glob(os.path.join(a.dir, "*.jpg")))
    if not paths:
        sys.exit(f"{a.dir}/ 裡沒有圖片(先跑 capture)")
    # 自動判斷 legacy pattern(舊版 OpenCV / calib.io 產生的板子，偶數列排列不同)
    best = None
    for legacy in (a.legacy, not a.legacy):
        board = make_board(legacy)
        res = detect_all(paths, board)
        total = sum(len(x) for x in res[0])
        print(f"legacy={legacy}: {len(res[2])}/{len(paths)} 張可用，共 {total} 個角點")
        if best is None or total > best[0]:
            best = (total, legacy, board, res)
    _, legacy, board, (obj_pts, img_pts, used, size) = best
    if len(used) < 10:
        print(f"警告：只有 {len(used)} 張可用，建議至少 15~30 張")
    flags = 0 if a.k3 else cv2.CALIB_FIX_K3
    rms, K, D, _, _, _, _, per_view = cv2.calibrateCameraExtended(
        obj_pts, img_pts, size, None, None, flags=flags,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 100, 1e-9))
    print(f"\n影像尺寸: {size[0]}x{size[1]}   legacy={legacy}")
    print(f"RMS 重投影誤差: {rms:.4f} px(< 1 px 算好)")
    print("K =\n", K)
    print("dist (k1 k2 p1 p2 k3) =", D.ravel())
    print("\n各張誤差 (px)：")
    for p, e in sorted(zip(used, per_view.ravel()), key=lambda x: -x[1]):
        mark = "  <-- 偏高，可考慮刪掉這張再算一次" if e > 2 * rms else ""
        print(f"  {os.path.basename(p)}: {e:.3f}{mark}")
    if tuple(size) != tuple(config.WEBCAM_SIZE):
        print(f"\n注意：照片是 {size[0]}x{size[1]}，但 minipick 用 {config.WEBCAM_SIZE[0]}x{config.WEBCAM_SIZE[1]}(config.WEBCAM_SIZE)")
    cam_txt = Path(a.dir, "camera.txt")
    name = cam_txt.read_text(encoding="utf-8").strip() if cam_txt.is_file() else None
    focus_txt = Path(a.dir, "focus.txt")
    focus = float(focus_txt.read_text()) if focus_txt.is_file() else None
    out = Path(a.out) if a.out else store.path("camera_intrinsics.yaml")
    if out.is_file():
        shutil.copy2(out, out.with_suffix(out.suffix + ".bak"))
        print(f"\n舊的內參備份成 {out.with_suffix(out.suffix + '.bak')}")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:          # 先寫到暫存資料夾再搬，--out 換名字也不會蓋到別的檔
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(store.save_intrinsics(K, D, size, rms, calib_dir=tmp, camera_name=name, focus=focus)), str(out))
    print(f"已存 {out}" + (f"(相機：{name}，之後 minipick 會優先自動選這台)" if name else ""))


def cmd_undistort(a):
    p = Path(a.calib) if a.calib else store.path("camera_intrinsics.yaml")
    fs = cv2.FileStorage(str(p), cv2.FILE_STORAGE_READ)
    K = fs.getNode("camera_matrix").mat()
    D = fs.getNode("distortion_coefficients").mat()
    w, h = int(fs.getNode("image_width").real()), int(fs.getNode("image_height").real())
    saved_focus = None if fs.getNode("focus").empty() else fs.getNode("focus").real()
    fs.release()
    if K is None:
        sys.exit(f"讀不到 {p}(先跑 calibrate)")
    cap, _ = open_cam(a.cam, w, h)
    focus = a.focus if a.focus is not None else saved_focus
    if focus is not None:                # 跟校正時同一個焦距，看到的才是真正的效果
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        cap.set(cv2.CAP_PROP_FOCUS, focus)
        print(f"焦距鎖在 {focus:g}")
    newK, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), 0)
    m1, m2 = cv2.initUndistortRectifyMap(K, D, None, newK, (w, h), cv2.CV_16SC2)
    win = "original | undistorted (q: quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1920, 540)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow(win, np.hstack([frame, cv2.remap(frame, m1, m2, cv2.INTER_LINEAR)]))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--legacy", action=argparse.BooleanOptionalAction, default=config.CHARUCO_LEGACY,
                    help="legacy ChArUco 排列(預設開啟，--no-legacy 關閉)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    s = sub.add_parser("board")
    s.add_argument("--out", default="board.png")
    s.set_defaults(fn=cmd_board)
    for name, fn in (("capture", cmd_capture), ("undistort", cmd_undistort)):
        s = sub.add_parser(name)
        s.add_argument("--cam", default=None, help="相機：index(2)、/dev/video2 或名字片段；不給 = 自動")
        s.add_argument("--width", type=int, default=config.WEBCAM_SIZE[0])
        s.add_argument("--height", type=int, default=config.WEBCAM_SIZE[1])
        s.add_argument("--dir", default=str(DEFAULT_DIR))
        s.add_argument("--calib", default=None, help="undistort 用的內參檔(預設 workspace/calibration/camera_intrinsics.yaml)")
        s.add_argument("--focus", type=float, default=None, help="undistort 時固定焦距值(預設用內參檔記錄的)")
        s.set_defaults(fn=fn)
    s = sub.add_parser("calibrate")
    s.add_argument("--dir", default=str(DEFAULT_DIR))
    s.add_argument("--out", default=None, help="預設寫進 workspace/calibration/camera_intrinsics.yaml(舊的備份成 .bak)")
    s.add_argument("--no-k3", dest="k3", action="store_false", help="固定 k3=0(畸變不大時比較穩)")
    s.set_defaults(fn=cmd_calibrate)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
