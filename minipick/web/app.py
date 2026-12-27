"""網頁介面：python -m minipick.web [--no-arm] [--no-camera] [--port 8000]

三個分頁：
  操作  拍照(或選範例照片) → pipeline → 看分割 / 高度 / 俯視圖 → 規劃 → 執行 / 自動迴圈
  校正  內參(ChArUco)、夾爪開口表、webcam 自動校正、快捷校正、碰桌面校正、ROI
  手臂  關節滑桿、夾爪、存「初始」/「夾到旁邊放開」姿態、立刻停止
所有會讓手臂動的 API 都要 {"confirm": true}；同一時間只跑一個工作(背景執行緒 + 日誌)。
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import threading
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_file, send_from_directory

from .. import config, executor, tags
from ..arm import motion
from ..arm.robot import Abort, connect
from ..calib import gripper as gripper_calib
from ..calib import intrinsics as intr_calib
from ..calib import store, workflows
from ..camera import Undistorter, open_webcam
from ..geometry import table_height_at
from ..kinematics import ArmModel
from ..planner import Planner
from .. import preview as grasp_preview

STATIC = Path(__file__).resolve().parent / "static"
app = Flask(__name__, static_folder=None)


class State:
    robot = None
    cam = None
    und = None
    job = None              # 目前在跑的工作名稱
    logs: list = []
    result = None           # 最後一次 pipeline 結果(含 _scene/_masks)
    plans: dict = {}        # object id → plan
    pending = None          # 校正結果(等使用者按「存」)
    charuco: list = []      # 內參校正拍的照片路徑(存在 workspace/charuco_images/，伺服器重開也還在)
    auto_stop = False
    auto_finish = False     # 「做完這個就停」：目前這一個夾完(或失敗)後回待命、結束迴圈，扭力保持
    roi_preview = None      # 在畫面上點出來、還沒存的 ROI(即時畫面用洋紅色畫)
    preview_t = 0.0         # 夾法預覽圖最後更新的時間(網頁用來重新載入)


S = State()


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line)
    try:                                    # 每天一個記錄檔：伺服器關掉後還查得到
        with open(config.LOG_DIR / time.strftime("minipick_%Y%m%d.log"), "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass
    S.logs.append(line)
    del S.logs[:-400]


def run_job(name, fn):
    """背景跑一個工作；同時只能一個。"""
    if S.job:
        return jsonify({"error": f"「{S.job}」還在跑"}), 409

    S.job = name                    # 在主執行緒就佔住，避免兩個請求同時開始

    def wrap():
        try:
            fn()
        except Abort as e:
            log(f"[{name}] 已停止：{e}")
        except Exception as e:
            log(f"[{name}] 失敗：{e}")
            traceback.print_exc()
        finally:
            S.job = None
    threading.Thread(target=wrap, daemon=True).start()
    return jsonify({"ok": True})


def need_confirm():
    if not (request.get_json(silent=True) or {}).get("confirm"):
        return jsonify({"error": "會讓手臂動的操作要 confirm:true"}), 400
    return None


def frame_bgr():
    if S.cam is None:
        raise RuntimeError("沒有 webcam(用 --no-camera 啟動時只能用範例照片)")
    return S.und(S.cam.read())


def current_K():
    if S.und is not None and S.und.ok:
        return S.und.K
    return store.intrinsics()[0]


def jpeg(img, q=85):
    ok, b = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return send_file(io.BytesIO(b.tobytes()), mimetype="image/jpeg")


def tojson(o):
    return json.loads(json.dumps(o, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))


# ── 頁面與狀態 ────────────────────────────────────────────────────────────
@app.get("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.get("/static/<path:p>")
def static_file(p):
    return send_from_directory(STATIC, p)


@app.get("/api/state")
def api_state():
    since = int(request.args.get("log", 0))
    calib = {n: store.path(n).is_file() for n in
             ("camera_intrinsics.yaml", "gripper_gap_table.json", "tag_to_base.json", "joint_offsets.json",
              "ee_tag_offset.json", "table_touch.json", "table_roi.json", "saved_poses.json")}
    r = S.robot
    st = {"job": S.job, "logs": S.logs[since:], "log_n": len(S.logs), "fake_arm": bool(r and r.fake),
          "camera": S.cam is not None, "calib": calib, "charuco_n": len(S.charuco),
          "focus": S.cam.focus_state() if S.cam is not None else None,
          "q": r.get_q().tolist() if r else None, "gripper": r.get_gripper() if r else None,
          "bounds": [b.tolist() for b in r.bounds()] if r else None, "joints": config.ARM_JOINTS,
          "poses": store.load("saved_poses.json", default={"poses": []})["poses"],
          "roi": store.roi(), "gap_table": store.gripper_table().tolist(), "pending": tojson({k: v for k, v in (S.pending or {}).items() if k not in ("X", "Y")}),
          "has_result": S.result is not None, "paused": bool(r and r.paused),
          "auto_finish": S.auto_finish and S.job == "自動夾取"}
    if S.result is not None:
        st["result"] = tojson({k: v for k, v in S.result.items() if not k.startswith("_")})
        st["plans"] = tojson({k: {kk: vv for kk, vv in p.items() if kk not in ("descent", "lift")}
                              for k, p in S.plans.items()})
        st["preview_t"] = S.preview_t
    return jsonify(st)


@app.post("/api/pause")
def api_pause():
    """暫停 / 繼續：手臂停在原地(扭力保持)，自動迴圈也停在下一步之前。"""
    on = bool((request.get_json(silent=True) or {}).get("on", True))
    if S.robot:
        S.robot.set_pause(on)
    log("[暫停] 手臂停在原地，按「繼續」接著做" if on else "[暫停] 繼續")
    return jsonify({"ok": True, "paused": on})


@app.post("/api/auto/finish")
def api_auto_finish():
    """自動迴圈：做完目前這一個就回待命停下(不關扭力、不中斷正在做的動作)。"""
    S.auto_finish = True
    log("[自動] 收到「做完這個就停」：這一個做完會回待命停下")
    return jsonify({"ok": True})


@app.post("/api/stop")
def api_stop():
    S.auto_stop = True
    if S.robot:
        S.robot.request_abort()
    log("[停止] 已送出")
    return jsonify({"ok": True})


# ── 相機 ──────────────────────────────────────────────────────────────────
@app.get("/api/live.jpg")
def api_live():
    """即時畫面 + 桌面 tag 座標軸 + ROI 框(人眼檢查校正對不對)。"""
    try:
        img = frame_bgr()
    except Exception as e:
        img = np.full((540, 960, 3), 40, np.uint8)
        cv2.putText(img, str(e)[:70], (20, 270), 0, 0.7, (255, 255, 255), 2)
        return jpeg(img)
    K = current_K()
    if K is not None and request.args.get("overlay", "1") == "1":
        overlay(img, K)
    w = int(request.args.get("w", 960))
    return jpeg(cv2.resize(img, (w, int(img.shape[0] * w / img.shape[1]))), 75)


def overlay(img, K):
    d = tags.detect_both(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), K)
    Km = np.array([[K["fx"], 0, K["cx"]], [0, K["fy"], K["cy"]], [0, 0, 1]])
    for key, col in (("table", (0, 200, 255)), ("ee", (255, 120, 0))):
        p = d[key]
        if p is None:
            continue
        cv2.polylines(img, [p["corners"].astype(np.int32)], True, col, 3)
        cv2.drawFrameAxes(img, Km, None, cv2.Rodrigues(p["R"])[0], p["t"], p["size"])
    tb = store.tag_to_base()
    if d["table"] is not None and tb is not None:
        R_ct, t_ct = d["table"]["R"], d["table"]["t"]

        def to_px(P):
            P = np.atleast_2d(P)
            Pc = ((P - tb[1]) @ tb[0]) @ R_ct.T + t_ct
            return np.stack([K["fx"] * Pc[:, 0] / Pc[:, 2] + K["cx"], K["fy"] * Pc[:, 1] / Pc[:, 2] + K["cy"]], 1)
        r = store.roi()
        for roi, col in ((r if r.get("enabled") else None, (0, 220, 255)), (S.roi_preview, (255, 0, 255))):
            if roi:
                c = store.roi_corners(roi)
                z = [workflows.table_height_at(x, y, tb) for x, y in c]
                cv2.polylines(img, [to_px(np.column_stack([c, z])).astype(np.int32)], True, col, 3)
        # 28cm 往下夾極限的圓弧
        a = np.radians(np.arange(-90, 91, 3))
        arc = np.column_stack([config.PAN_AXIS_XY[0] + config.VERTICAL_REACH_M * np.cos(a),
                               config.VERTICAL_REACH_M * np.sin(a)])
        arc = np.column_stack([arc, [workflows.table_height_at(x, y, tb) for x, y in arc]])
        cv2.polylines(img, [to_px(arc).astype(np.int32)], False, (80, 80, 255), 2)
        if S.robot is not None:   # 手臂骨架(模型)：跟畫面上的手臂對得上 = 校正 OK
            sk = ArmModel.from_calibration().skeleton(S.robot.get_q())
            cv2.polylines(img, [to_px(sk).astype(np.int32)], False, (60, 255, 60), 3)


@app.post("/api/capture")
def api_capture():
    """拍一張(去畸變後)存到 captures/，連同當下關節角度(<名>.robot.json)。"""
    img = frame_bgr()
    name = time.strftime("cap_%Y%m%d_%H%M%S")
    p = config.CAPTURE_DIR / f"{name}.jpg"
    cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if S.robot is not None:
        q = S.robot.get_q()
        p.with_suffix(".robot.json").write_text(json.dumps(
            {"joints_deg": dict(zip(config.ARM_JOINTS, q.tolist()))}, indent=2), encoding="utf-8")
    return jsonify({"ok": True, "image": str(p)})


@app.get("/api/images")
def api_images():
    caps = sorted(config.CAPTURE_DIR.glob("*.jpg"), reverse=True)[:20]
    samples = sorted((config.REPO_DIR / "samples" / "images").glob("*.jpg"))
    return jsonify({"images": [str(p) for p in caps + samples]})


# ── pipeline / 規劃 / 執行 ──────────────────────────────────────────────────
@app.post("/api/run")
def api_run():
    body = request.get_json(silent=True) or {}

    def job():
        image = body.get("image")
        joints = None
        if not image:                                   # 現在拍
            img = frame_bgr()
            image = str(config.CAPTURE_DIR / time.strftime("cap_%Y%m%d_%H%M%S.jpg"))
            cv2.imwrite(image, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if S.robot is not None:
                joints = S.robot.get_q().tolist()
                Path(image).with_suffix(".robot.json").write_text(json.dumps(
                    {"joints_deg": dict(zip(config.ARM_JOINTS, joints))}), encoding="utf-8")
        from ..vision import pipeline
        S.result = pipeline.run(image, joints=joints, log=log)
        S.result["_name"] = Path(image).stem
        S.plans = {}
        if S.robot is not None:          # 跟原專題一樣：分析完直接算夾法預覽
            plan_all()
    return run_job("分析", job)


@app.get("/api/result/<name>")
def api_result_img(name):
    if S.result is None or name not in ("annotated.jpg", "height.jpg", "top_view.jpg", "grasp_preview.jpg"):
        return "", 404
    return send_file(config.RESULT_DIR / S.result["_name"] / name)


def make_planner():
    return Planner(ArmModel.from_calibration(), store.tag_to_base(), store.gripper_table(), S.robot.bounds())


def render_preview(highlight=None):
    """把 S.plans 畫成 results/<名>/grasp_preview.jpg。"""
    r = S.result
    d = config.RESULT_DIR / r["_name"]
    base = cv2.imread(str(d / "annotated.jpg"))
    if base is None:
        return
    img = grasp_preview.render(base, r, S.plans, ArmModel.from_calibration(), highlight=highlight)
    cv2.imwrite(str(d / "grasp_preview.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    S.preview_t = time.time()


def plan_all(log=log):
    """夾法預覽：pick order 裡每個物體規劃一次(不動手臂)，結果存進 S.plans，畫預覽圖。"""
    r, planner, q = S.result, make_planner(), S.robot.get_q()
    S.plans = {}
    for o in r["objects"]:
        if o["supports"]:
            S.plans[o["id"]] = {"ok": False, "why": "上面還壓著 " + "、".join(f"#{a}" for a in o["supports"]) + "，要先夾上面的"}
            continue
        p = planner.plan(o, r["_scene"], r["_masks"], r["objects"], q, log=lambda *_: None)
        p["_t"], p["_q_at_plan"] = time.time(), q.tolist()
        S.plans[o["id"]] = p
    render_preview()
    ok = [k for k, p in S.plans.items() if p.get("ok")]
    log(f"[夾法預覽] {len(ok)}/{len(S.plans)} 個規劃得出來" +
        "".join(f"；#{k} {p['why']}" for k, p in S.plans.items() if not p.get("ok")))


@app.post("/api/preview")
def api_preview():
    if S.result is None:
        return jsonify({"error": "先分析一張照片"}), 400
    return run_job("夾法預覽", plan_all)


@app.post("/api/plan")
def api_plan():
    oid = int((request.get_json(silent=True) or {})["id"])

    def job():
        r = S.result
        obj = next(o for o in r["objects"] if o["id"] == oid)
        p = make_planner().plan(obj, r["_scene"], r["_masks"], r["objects"], S.robot.get_q(), log=log)
        p["_t"] = time.time()
        p["_q_at_plan"] = S.robot.get_q().tolist()
        S.plans[oid] = p
        if not p["ok"]:
            log(f"[規劃] #{oid} 規劃不出來：{p['why']}")
        render_preview(highlight=oid)
    return run_job("規劃", job)


@app.get("/api/plan_preview/<int:oid>.jpg")
def api_plan_preview(oid):
    """把規劃好的下降路徑(指尖)畫在照片上。"""
    r, p = S.result, S.plans.get(oid)
    img = cv2.imread(str(config.RESULT_DIR / r["_name"] / "annotated.jpg"))
    if p and p.get("ok"):
        arm = ArmModel.from_calibration()
        tips = np.array([arm.fingertip(q) for q in p["descent"] + p["lift"]])
        sc = r["_scene"]
        tz = np.array([workflows.table_height_at(x, y, sc.tag_to_base) for x, y in tips[:, :2]])
        uv = sc.project_h(tips[:, :2], tips[:, 2] - tz).astype(np.int32)
        cv2.polylines(img, [uv], False, (0, 255, 255), 3)
        cv2.circle(img, tuple(uv[len(p["descent"]) - 1]), 9, (0, 0, 255), -1)
        sk = arm.skeleton(p["q_grasp"])
        skz = np.array([workflows.table_height_at(x, y, sc.tag_to_base) for x, y in sk[:, :2]])
        cv2.polylines(img, [sc.project_h(sk[:, :2], sk[:, 2] - skz).astype(np.int32)], False, (60, 255, 60), 4)
    return jpeg(cv2.resize(img, (1280, 720)))


def pick_speed(body):
    """網頁「夾取速度」滑桿的值；沒給或格式不對就用預設，超出範圍就夾到範圍內。"""
    try:
        s = float(body.get("speed", config.PICK_SPEED_DEFAULT))
    except (TypeError, ValueError):
        s = config.PICK_SPEED_DEFAULT
    if not np.isfinite(s):
        s = config.PICK_SPEED_DEFAULT
    return float(np.clip(s, config.PICK_SPEED_MIN, config.PICK_SPEED_MAX))


@app.post("/api/execute")
def api_execute():
    bad = need_confirm()
    if bad:
        return bad
    body = request.get_json()
    oid, speed = int(body["id"]), pick_speed(body)
    p = S.plans.get(oid)
    if not p or not p.get("ok"):
        return jsonify({"error": "這個物體還沒有成功的規劃"}), 400

    def job():
        ok, msg = executor.execute(S.robot, p, log=log, speed=speed)
        log(f"[執行] #{oid}：{msg}")
        S.plans.pop(oid, None)
    return run_job("執行", job)


@app.post("/api/auto")
def api_auto():
    bad = need_confirm()
    if bad:
        return bad
    body = request.get_json()
    max_n, speed = int(body.get("max", 10)), pick_speed(body)
    confirm_each = bool(body.get("confirm_each"))
    step, delay = motion.speed_params(speed)

    def job():
        S.auto_stop = S.auto_finish = False
        S.robot.clear_abort()
        S.robot.set_pause(False)
        if not store.roi().get("enabled"):
            raise RuntimeError("先在校正分頁設定並啟用 ROI")
        home = store.saved_pose("初始")
        if home is None or store.saved_pose("夾到旁邊放開") is None:
            raise RuntimeError("先存「初始」和「夾到旁邊放開」兩個姿態")
        fails, last_xy, done = {}, None, 0
        from ..vision import pipeline
        while done < max_n and not S.auto_stop and not S.auto_finish:
            S.robot.check_abort()           # 暫停中就在這裡等；按停止就結束
            motion.interpolate_move(S.robot, [home["joints_deg"][j] for j in config.ARM_JOINTS],
                                    max_step=step, delay=delay)
            time.sleep(0.5)
            img = frame_bgr()
            path = str(config.CAPTURE_DIR / time.strftime("auto_%Y%m%d_%H%M%S.jpg"))
            cv2.imwrite(path, img)
            S.result = pipeline.run(path, joints=S.robot.get_q().tolist(), log=log)
            S.result["_name"] = Path(path).stem
            objs = [o for o in S.result["objects"] if o["in_roi"]]
            if last_xy is not None and any(np.hypot(*(np.array(o["position_base_m"][:2]) - last_xy)) < 0.03 for o in objs):
                key = tuple(np.round(last_xy, 2))
                fails[key] = fails.get(key, 0) + 1
                log(f"[自動] 上一個好像沒被夾走(第 {fails[key]} 次)")
                if sum(fails.values()) >= 3:
                    raise RuntimeError("連續 3 次沒夾走，停下來")
            if not objs:
                log("[自動] ROI 清空了，完成")
                return
            planner, picked = make_planner(), False
            for o in objs:
                if o["supports"] or fails.get(tuple(np.round(o["position_base_m"][:2], 2)), 0) >= 2:
                    continue
                p = planner.plan(o, S.result["_scene"], S.result["_masks"], S.result["objects"], S.robot.get_q(), log=log)
                if not p["ok"]:
                    log(f"[自動] #{o['id']} 規劃不出來：{p['why']}")
                    continue
                p["_t"], p["_q_at_plan"] = time.time(), S.robot.get_q().tolist()
                S.plans = {o["id"]: p}
                render_preview(highlight=o["id"])
                if confirm_each:
                    log(f"[自動] #{o['id']} 的夾法預覽好了(分析結果卡片)。按「繼續」執行，「立刻停止」取消")
                    S.robot.set_pause(True)
                    S.robot.check_abort()
                ok, msg = executor.execute(S.robot, p, log=log, speed=speed)
                log(f"[自動] #{o['id']}：{msg}")
                if not ok and "滑掉" not in msg:
                    raise RuntimeError(msg)
                last_xy, picked = np.array(o["position_base_m"][:2]), True
                done += 1
                break
            if not picked:
                raise RuntimeError("ROI 裡的物體都規劃不出來")
        if S.auto_finish:
            motion.interpolate_move(S.robot, [home["joints_deg"][j] for j in config.ARM_JOINTS], max_step=step, delay=delay)
            log("[自動] 這一個做完了，已回待命停下(扭力保持)")
        log("[自動] 結束")
    return run_job("自動夾取", job)


# ── 手臂 ──────────────────────────────────────────────────────────────────
@app.post("/api/move")
def api_move():
    bad = need_confirm()
    if bad:
        return bad
    q = np.asarray(request.get_json()["q"], float)

    def job():
        with S.robot.lock:
            S.robot.clear_abort()
            _, e = motion.interpolate_move(S.robot, q)
            log(f"[手臂] {'到了' if not e else e}")
    return run_job("移動", job)


# ── 3D 姿態預覽(只算、不動手臂) ──
@app.get("/api/arm/mesh")
def api_arm_mesh():
    """簡化過的手臂網格(tools/build_arm_mesh.py)。座標 int16 × unit_m，連桿自己的座標系。"""
    d = np.load(config.PKG_DIR / "assets" / "arm_mesh.npz")
    b64 = lambda a, t: base64.b64encode(a.astype(t).tobytes()).decode()      # noqa: E731
    keys = [k[:-2] for k in d.files if k.endswith("|v")]
    return jsonify({"unit_m": float(d["unit_m"]),
                    "parts": [dict(zip(("link", "part"), k.split("|")), v=b64(d[k + "|v"], "<i2"), f=b64(d[k + "|f"], "<u2"))
                              for k in keys]})


@app.get("/api/arm/preview")
def api_arm_preview():
    """滑桿的角度 → 每個連桿的位置(含零點修正)、離桌高度，加上手臂目前的位置。"""
    if S.robot is None:
        return jsonify({"error": "手臂沒連線"}), 400
    try:
        q = np.array([float(v) for v in request.args["q"].split(",")])
        pct = float(request.args["g"])
        assert len(q) == len(config.ARM_JOINTS) and np.isfinite([*q, pct]).all()
    except (KeyError, ValueError, AssertionError):
        return jsonify({"error": "q 要 5 個角度，g 要夾爪開度(%)"}), 400
    arm, tb = ArmModel.from_calibration(), store.tag_to_base()
    q0, g0 = np.asarray(S.robot.get_q(), float)[:5], S.robot.get_gripper()

    def clear(qq, g):       # 最低點離桌多高；底座和肩膀本來就在桌面旁邊，不算
        P = arm.surface_points(qq, g, skip=("base_link", "shoulder_link"))
        return float((P[:, 2] - (table_height_at(P[:, 0], P[:, 1], tb) if tb else 0.0)).min())

    def pose(qq, g):
        return {"frames": {k: T.T.ravel().tolist() for k, T in arm.link_frames(qq, g).items()}, "clear_m": clear(qq, g)}
    # 跟 motion.interpolate_move 一樣的走法：每個關節同速，先到的先停。夾爪在移動時不動
    n = max(1, int(np.ceil(np.abs(q - q0).max() / config.SLOW_STEP_DEG)))
    path = [q0 + np.clip(q - q0, -k * config.SLOW_STEP_DEG, k * config.SLOW_STEP_DEG) for k in range(1, n + 1)]
    table = {"plane": [0, 0, 0], "tag": None, "roi": None, "calibrated": tb is not None}
    if tb:
        z0 = float(table_height_at(0, 0, tb))
        table["plane"] = [z0, float(table_height_at(1, 0, tb)) - z0, float(table_height_at(0, 1, tb)) - z0]
        h = config.TABLE_TAG_SIZE_M / 2
        table["tag"] = [(tb[0] @ [x, y, 0] + tb[1])[:2].tolist() for x, y in ((-h, -h), (h, -h), (h, h), (-h, h))]
        r = store.roi()
        if r.get("enabled"):
            table["roi"] = np.asarray(store.roi_corners(r), float).tolist()
    tip = arm.fingertip(q)
    return jsonify({"target": pose(q, pct), "current": pose(q0, g0), "table": table,
                    "differs": bool(np.abs(q - q0).max() > 1.5 or abs(pct - g0) > 3),
                    "path_clear_m": min(clear(p, g0) for p in path), "tip_m": tip.tolist()})


@app.post("/api/gripper")
def api_gripper():
    bad = need_confirm()
    if bad:
        return bad
    pct = float(request.get_json()["pct"])

    def job():
        with S.robot.lock:
            S.robot.clear_abort()
            g = motion.move_gripper(S.robot, pct)
            log(f"[夾爪] {g:.1f}%")
    return run_job("夾爪", job)


@app.post("/api/pose/save")
def api_pose_save():
    note = request.get_json()["note"]
    d = store.load("saved_poses.json", default={"poses": []})
    d["poses"] = [p for p in d["poses"] if p.get("note") != note]
    d["poses"].append({"id": f"{abs(hash((note, time.time()))) % 16 ** 8:08x}", "note": note,
                       "joints_deg": dict(zip(config.ARM_JOINTS, S.robot.get_q().tolist())),
                       "gripper_pct": S.robot.get_gripper(), "created_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    store.save("saved_poses.json", d)
    log(f"[姿態] 存了「{note}」")
    return jsonify({"ok": True})


@app.post("/api/torque")
def api_torque():
    on = bool(request.get_json()["on"])
    S.robot.torque(on)
    log(f"[手臂] 扭力{'開' if on else '關(可以用手扳)'}")
    return jsonify({"ok": True})


# ── 校正 ──────────────────────────────────────────────────────────────────
@app.get("/api/charuco/board.png")
def api_board():
    ok, b = cv2.imencode(".png", intr_calib.board_image())
    return send_file(io.BytesIO(b.tobytes()), mimetype="image/png", download_name="charuco_A4_600dpi.png")


@app.get("/api/charuco/live.jpg")
def api_charuco_live():
    raw = S.cam.read()
    _, _, vis = intr_calib.detect(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY))
    return jpeg(cv2.resize(vis, (960, 540)), 70)


CHARUCO_DIR = config.HOME / "charuco_images"      # 跟 tools/charuco_calib.py 同一個資料夾


def charuco_files():
    return sorted(CHARUCO_DIR.glob("*.png"))


@app.post("/api/camera/focus")
def api_camera_focus():
    """lock=true 鎖在目前焦距(先讓板子對焦清楚)；lock=false 回自動對焦。"""
    if S.cam is None:
        return jsonify({"error": "沒有 webcam"}), 400
    if not S.cam.focus_ok:
        return jsonify({"error": "這台相機不支援對焦控制(定焦鏡頭)，不用鎖，直接拍"}), 400
    if request.get_json().get("lock"):
        v = S.cam.lock_focus()
        log(f"[相機] 焦距鎖定在 {v:g}")
    else:
        S.cam.auto_focus()
        log("[相機] 自動對焦")
    return jsonify({"ok": True, **S.cam.focus_state()})


@app.post("/api/charuco/shot")
def api_charuco_shot():
    if S.cam is None:
        return jsonify({"error": "沒有 webcam"}), 400
    if S.cam.focus_ok and not S.cam.focus_locked:
        return jsonify({"error": "先讓板子對焦清楚，按「鎖定焦距」再拍(拍到一半焦距變了，內參就不準)"}), 400
    raw = S.cam.read()                                       # 內參要用「沒去畸變」的原始畫面
    cc, _, _ = intr_calib.detect(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY))
    if cc is None:
        return jsonify({"error": "看不到板子(角點 < 6)"}), 400
    CHARUCO_DIR.mkdir(parents=True, exist_ok=True)
    files = charuco_files()
    n = int(files[-1].stem.rsplit("_", 1)[-1]) + 1 if files and files[-1].stem.rsplit("_", 1)[-1].isdigit() else len(files)
    p = CHARUCO_DIR / f"img_{n:03d}.png"
    cv2.imwrite(str(p), raw)
    (CHARUCO_DIR / "camera.txt").write_text(getattr(S.cam, "name", "") or "", encoding="utf-8")
    if S.cam.focus_locked:
        (CHARUCO_DIR / "focus.txt").write_text(f"{S.cam.focus_value:g}", encoding="utf-8")
    S.charuco = charuco_files()
    return jsonify({"ok": True, "n": len(S.charuco), "corners": int(len(cc))})


@app.post("/api/charuco/clear")
def api_charuco_clear():
    """刪掉拍過的校正照片，重新拍(換相機、換解析度、或想整組重來時)。"""
    for p in charuco_files() + [CHARUCO_DIR / "camera.txt", CHARUCO_DIR / "focus.txt"]:
        p.unlink(missing_ok=True)
    S.charuco = []
    log("[內參] 校正照片已清空")
    return jsonify({"ok": True, "n": 0})


@app.post("/api/charuco/calibrate")
def api_charuco_calibrate():
    def job():
        paths = charuco_files()
        r = intr_calib.calibrate([cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in paths])
        name = getattr(S.cam, "name", None)
        cam_txt, focus_txt = CHARUCO_DIR / "camera.txt", CHARUCO_DIR / "focus.txt"
        if cam_txt.is_file():
            name = cam_txt.read_text(encoding="utf-8").strip() or name
        focus = float(focus_txt.read_text()) if focus_txt.is_file() else None
        store.save_intrinsics(r["K"], r["dist"], r["size"], r["rms"], camera_name=name, focus=focus)
        S.und = Undistorter()
        log(f"[內參] {r['n']}/{len(paths)} 張可用，重投影誤差 RMS {r['rms']:.3f}px(< 0.5 很好，> 1 要重拍)，已存"
            + (f"；焦距 {focus:g} 也記下來了，之後開相機會自動鎖回" if focus is not None else ""))
        worst = sorted(zip(r["per_view"], (paths[i].name for i in r["used"])), reverse=True)[:3]
        bad = [f"{n} {e:.2f}px" for e, n in worst if e > 2 * r["rms"]]
        if bad:
            log(f"[內參] 誤差特別大的照片：{'、'.join(bad)}(在 {CHARUCO_DIR} 刪掉它再按一次「計算並存」)")
    return run_job("內參校正", job)


@app.post("/api/gripper_table")
def api_gripper_table():
    pts = request.get_json()["points"]
    gripper_calib.save_table([(p[0], p[1] / 1000.0) for p in pts])      # 網頁輸入 mm
    log(f"[夾爪] 開口表已存：{pts}")
    return jsonify({"ok": True})


@app.post("/api/calib/kinematic")
def api_calib_kin():
    bad = need_confirm()
    if bad:
        return bad

    def job():
        M, q = workflows.kinematic_session(S.robot, S.cam, S.und, log=log)
        r = workflows.solve_kinematic(M, q)
        r["kind"] = "kinematic"
        S.pending = r
        log(f"[運動學] {len(M)} 個姿態，殘差 RMSE {r['rmse_pos_mm']:.1f}mm，桌面傾角 {r['tilt_deg']:.1f}°，"
            f"δ = {', '.join(f'{k} {v:+.1f}°' for k, v in r['offsets_deg'].items())} → 看過沒問題按「存」")
    return run_job("webcam 自動校正", job)


@app.post("/api/calib/quick")
def api_calib_quick():
    def job():
        r = workflows.quick_session(S.robot, S.cam, S.und, log=log)
        r["kind"] = "quick"
        S.pending = r
    return run_job("快捷校正", job)


@app.post("/api/calib/touch")
def api_calib_touch():
    bad = need_confirm()
    if bad:
        return bad

    def job():
        r = workflows.touch_session(S.robot, log=log)
        r["kind"] = "touch"
        S.pending = r
        if r["ok"]:
            log(f"[碰桌面] {r['n']} 點，平均 e = {r['mean_e_m'] * 1000:+.1f}mm，殘差 {r['rms_residual_m'] * 1000:.1f}mm → 按「存」")
    return run_job("碰桌面校正", job)


@app.post("/api/calib/save")
def api_calib_save():
    r = S.pending
    if not r:
        return jsonify({"error": "沒有待存的校正結果"}), 400
    {"kinematic": workflows.save_kinematic, "quick": workflows.save_quick, "touch": workflows.save_touch}[r["kind"]](r)
    log(f"[校正] {r['kind']} 已存")
    S.pending = None
    return jsonify({"ok": True})


@app.post("/api/roi")
def api_roi():
    r = request.get_json()
    r = {"enabled": bool(r.get("enabled", True)), "center_m": [float(v) for v in r["center_m"]],
         "size_m": [float(v) for v in r["size_m"]], "yaw_deg": float(r.get("yaw_deg", 0))}
    store.save("table_roi.json", r)
    S.roi_preview = None
    warn = workflows.roi_reach_warnings(r)
    for w in warn:
        log(f"[ROI] 注意：{w}")
    return jsonify({"ok": True, "warnings": warn})


@app.post("/api/roi/from_pixels")
def api_roi_from_pixels():
    """網頁上在即時畫面點的角(0~1 的相對位置) → 建議的 ROI(還沒存，畫成洋紅色給人看)。"""
    pts = (request.get_json() or {}).get("points") or []
    if not pts:
        S.roi_preview = None
        return jsonify({"ok": True})
    tb = store.tag_to_base()
    if tb is None:
        return jsonify({"error": "先做 webcam 自動校正(或快捷校正)，才知道畫面上的點在底座的哪裡"}), 400
    try:
        img = frame_bgr()
        K = current_K()
        tag = tags.detect_table_tag(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), K)
        if tag is None:
            return jsonify({"error": "現在畫面裡看不到桌面 tag(id 0)"}), 400
        h, w = img.shape[:2]
        px = np.asarray(pts, float) * [w, h]
        xy = workflows.pixels_to_base_xy(px, K, tag[:2], tb)
        r = workflows.roi_from_points(xy)
    except (ValueError, RuntimeError) as e:
        return jsonify({"error": str(e)}), 400
    S.roi_preview = r
    return jsonify({"ok": True, "roi": r, "points_base_m": np.round(xy, 3).tolist(),
                    "warnings": workflows.roi_reach_warnings(r)})


@app.post("/api/install_samples")
def api_install_samples():
    store.install_samples(force=bool((request.get_json(silent=True) or {}).get("force")))
    S.und = Undistorter()
    log("[設定] 已把 samples/calibration 複製到工作資料夾(離線 demo 用；實機請自己重新校正)")
    return jsonify({"ok": True})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-arm", action="store_true", help="不連手臂(假手臂)")
    ap.add_argument("--no-camera", action="store_true", help="不開 webcam(只能分析範例照片)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--use-original", nargs="?", const="", metavar="原專題資料夾",
                    help="整套校正直接用原專題的：內參、夾爪開口表、初始 / 放置姿態、關節零點、夾爪 tag、"
                         "桌面 tag → 底座、碰桌面、ROI，加上 LeRobot 馬達校正(有警告)。給資料夾就從那裡讀(只讀)，"
                         "不給就用 repo 內附的 samples/calibration(同一份，clone 下來就能用)。之後在 minipick 裡重做過的會保留")
    ap.add_argument("--force-original", action="store_true", help="跟 --use-original 一起用：重做過的也全部蓋回原專題的")
    a = ap.parse_args()
    config.ensure_dirs()
    if store.tag_to_base() is None and a.no_arm:
        store.install_samples()
        log("[設定] 工作資料夾沒有校正檔，先放入範例校正(離線 demo 用)")
    if a.use_original is not None:
        try:
            store.use_original(a.use_original or None, log=log, force=a.force_original)
        except FileNotFoundError as e:
            raise SystemExit(f"--use-original：{e}")
    S.robot = connect(a.no_arm, log=log)
    if not a.no_camera:
        try:
            S.cam = open_webcam(log=log)
        except Exception as e:
            log(f"[相機] {e}")
    S.und = Undistorter()
    S.charuco = charuco_files()
    if S.charuco:
        log(f"[內參] {CHARUCO_DIR} 裡已經有 {len(S.charuco)} 張校正照片(可以繼續加拍，或按「清空重拍」)")
    log(f"開啟瀏覽器：http://{a.host}:{a.port}")
    app.run(host=a.host, port=a.port, threaded=True)


if __name__ == "__main__":
    main()
