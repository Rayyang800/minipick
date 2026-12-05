"""不用手臂、不用相機，用範例照片跑完整流程：pipeline → 依 pick order 規劃 → 假手臂執行。
python tools/offline_demo.py [samples/images/demo1.jpg]
結果在 workspace/results/<照片名>/(annotated.jpg / height.jpg / top_view.jpg / result.json)。"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from minipick import config, executor  # noqa: E402
from minipick.arm.robot import FakeRobot  # noqa: E402
from minipick.calib import store  # noqa: E402
from minipick.kinematics import ArmModel  # noqa: E402
from minipick.planner import Planner  # noqa: E402
from minipick.vision import pipeline  # noqa: E402


def main():
    image = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "samples/images/demo1.jpg")
    config.ensure_dirs()
    if store.tag_to_base() is None:
        store.install_samples()
        print("(workspace/calibration 沒有校正檔，先放入範例校正)")
    r = pipeline.run(image)
    robot = FakeRobot(r["joints_deg"] or (0, -58, 59.5, -19, -101))
    planner = Planner(ArmModel.from_calibration(), store.tag_to_base(), store.gripper_table(), robot.bounds())
    objs = list(r["objects"])
    print("\n=== 依 pick order 模擬夾取(只夾 ROI 內、上面沒壓東西的) ===")
    for oid in r["pick_order"]:
        o = next(x for x in objs if x["id"] == oid)
        if not o["in_roi"]:
            print(f"#{oid}: ROI 外，跳過")
            continue
        if any(x["id"] in o["supports"] for x in objs):
            print(f"#{oid}: 上面還壓著東西，跳過")
            continue
        p = planner.plan(o, r["_scene"], r["_masks"], objs, robot.get_q())
        if not p["ok"]:
            print(f"#{oid}: 規劃不出來 — {p['why']}")
            continue
        p["_t"], p["_q_at_plan"] = time.time(), robot.get_q().tolist()
        ok, msg = executor.execute(robot, p, log=lambda *a: None)
        print(f"#{oid}: 假手臂執行 {msg}")
        objs = [x for x in objs if x["id"] != oid]        # 假裝被拿走了
    print(f"\n結果圖：{config.RESULT_DIR / Path(image).stem}")


if __name__ == "__main__":
    main()
