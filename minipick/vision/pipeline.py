"""整條視覺 pipeline(一張照片 → 物體清單 + pick order)。

  1. 讀圖(已去畸變)、偵測桌面 tag(id 0) → camera_to_tag
  2. SAM2 自動分割
  3. Depth Anything V2 → 用 tag + 整張桌面 + 手臂錨點對齊成公尺深度
  3b 高度圖補分割
  4. 空間分析(剔除 / 去重複 / 疊放 / pick order)
  5. 存結果與圖

用法：python -m minipick.vision.pipeline samples/images/demo1.jpg
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .. import config, tags
from ..calib import store
from ..kinematics import ArmModel
from . import depth as D
from . import proposals, segment, spatial, visualize


def load_sidecar(image_path):
    """照片旁邊的 <名>.robot.json(拍照當下的關節角度) 和 <名>.intrinsics.json(可選)。"""
    p = Path(image_path)
    robot = p.with_suffix(".robot.json")
    intr = p.with_suffix(".intrinsics.json")
    joints = None
    if robot.is_file():
        j = json.loads(robot.read_text(encoding="utf-8"))["joints_deg"]
        joints = [j[k] for k in config.ARM_JOINTS]
    K = json.loads(intr.read_text(encoding="utf-8")) if intr.is_file() else None
    return joints, K


def run(image_path, out_dir=None, calib_dir=None, joints=None, K=None, use_proposals=True, log=print):
    t0 = time.time()
    image_path = Path(image_path)
    out_dir = Path(out_dir or config.RESULT_DIR / image_path.stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    sc_joints, sc_K = load_sidecar(image_path)
    joints = joints if joints is not None else sc_joints
    if K is None:
        K = sc_K or store.intrinsics(calib_dir)[0]
    if K is None:
        raise RuntimeError("沒有相機內參：先做內參校正，或在照片旁放 <名>.intrinsics.json")
    tb = store.tag_to_base(calib_dir)
    if tb is None:
        raise RuntimeError("沒有 tag_to_base.json：先做 webcam 自動校正或快捷校正")

    bgr = cv2.imread(str(image_path))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    H, W = rgb.shape[:2]
    timing = {}

    # 1. tag
    tag = tags.detect_table_tag(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), K)
    if tag is None:
        raise RuntimeError("看不到桌面 tag(id 0)：被擋住了？或線壓到 tag 白邊？")
    R_ct, t_ct, corners = tag
    log(f"[1] 桌面 tag：距相機 {np.linalg.norm(t_ct) * 100:.0f}cm")

    # 2. SAM2
    t = time.time()
    segs = segment.segment_auto(rgb, corners, log=log)
    timing["sam2_s"] = time.time() - t

    # 3. 深度
    t = time.time()
    rel = D.relative_depth(rgb)
    arm_pts = None
    if joints is not None:
        arm_pts = ArmModel.from_calibration(calib_dir).surface_points(joints)
    apx, az = D.arm_anchors(arm_pts, R_ct, t_ct, tb, K, (H, W))
    metric, dinfo = D.fit_metric(rel, R_ct, t_ct, corners, K, apx, az)
    timing["depth_s"] = time.time() - t
    log(f"[3] 深度對齊：桌面 inlier {dinfo['table_inlier_frac'] * 100:.0f}%，tag RMSE {dinfo['tag_rmse_m'] * 1000:.1f}mm，"
        f"手臂錨點 {dinfo['arm_anchors_used']} 個"
        + (f"(平均誤差 {dinfo['arm_anchor_mae_m'] * 1000:.1f}mm)" if dinfo.get("arm_anchor_mae_m") is not None else ""))
    scene = spatial.Scene(metric, K, (R_ct, t_ct), tb)
    arm = spatial.arm_mask(scene, arm_pts) if arm_pts is not None else None

    # 3b
    if use_proposals:
        t = time.time()
        segs += proposals.propose(rgb, scene, [s["mask"] for s in segs], arm, log=log)
        timing["proposals_s"] = time.time() - t

    # 4
    masks = {i + 1: s["mask"] for i, s in enumerate(segs)}
    scores = {i + 1: s["score"] for i, s in enumerate(segs)}
    sources = {i + 1: s["source"] for i, s in enumerate(segs)}
    log(f"[4] 空間分析：{len(masks)} 個 mask")
    res = spatial.analyze(scene, masks, scores, arm, log=log)
    r = store.roi(calib_dir)
    for o in res["objects"]:
        o["source"] = sources[o["id"]]
        o["in_roi"] = bool(store.in_roi(o["position_base_m"], r))

    # 5. 存檔
    roi_px = None
    if r.get("enabled"):
        roi_px = scene.project_h(store.roi_corners(r), 0.0)
    cv2.imwrite(str(out_dir / "annotated.jpg"),
                visualize.annotated(rgb, masks, res, roi_px, [x["id"] for x in res["rejected"]]))
    cv2.imwrite(str(out_dir / "height.jpg"), visualize.height_map(scene))
    cv2.imwrite(str(out_dir / "top_view.jpg"), visualize.top_view(res))
    np.savez_compressed(out_dir / "masks.npz", **{str(k): v for k, v in masks.items()})
    np.save(out_dir / "depth.npy", metric.astype(np.float16))
    timing["total_s"] = time.time() - t0
    try:                     # 模型留在 GPU 上(下次不用重載)，但把暫存釋放掉
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    out = {k: v for k, v in res.items() if not k.startswith("_")}
    out.update({"image": str(image_path), "camera_to_tag": {"R": R_ct.tolist(), "t": t_ct.tolist()},
                "depth_align": dinfo, "joints_deg": joints, "timing": timing})
    (out_dir / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[5] 完成 {timing['total_s']:.1f}s，pick order = {res['pick_order']} → {out_dir}")
    out["_scene"], out["_masks"] = scene, masks
    return out


def main():
    ap = argparse.ArgumentParser(description="跑一次視覺 pipeline")
    ap.add_argument("image")
    ap.add_argument("--out", default=None)
    ap.add_argument("--calib", default=None, help="校正資料夾(預設 workspace/calibration；沒有就用 samples)")
    ap.add_argument("--no-proposals", action="store_true")
    a = ap.parse_args()
    calib = a.calib
    if calib is None and store.tag_to_base() is None:
        calib = str(config.REPO_DIR / "samples" / "calibration")
        print(f"(workspace 沒有校正檔，改用 {calib})")
    run(a.image, a.out, calib, use_proposals=not a.no_proposals)


if __name__ == "__main__":
    main()
