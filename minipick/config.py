"""所有可調參數集中在這裡。

數字大多是原專題在實機上調出來的(SO-101 + 1080p webcam 斜拍 + 桌面 AprilTag)。
換了桌面、相機角度或物體種類，先改這裡，不要去改演算法本體。
"""
from __future__ import annotations

import os
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
REPO_DIR = PKG_DIR.parent

# 工作資料夾：校正結果、拍的照片、pipeline 輸出都放這裡。用環境變數 MINIPICK_HOME 可以換位置。
HOME = Path(os.environ.get("MINIPICK_HOME", REPO_DIR / "workspace")).resolve()
CALIB_DIR = HOME / "calibration"
CAPTURE_DIR = HOME / "captures"
RESULT_DIR = HOME / "results"
LOG_DIR = HOME / "logs"          # 網頁記錄每天一個檔(伺服器關掉後還查得到)
CHECKPOINT_DIR = Path(os.environ.get("MINIPICK_CKPT", REPO_DIR / "checkpoints"))

# ── 硬體 ────────────────────────────────────────────────────────────────
SERIAL_PORT = os.environ.get("SO101_PORT", "")                   # 空字串 = 自動找(見 arm/robot.py 的 arm_port_candidates)
ROBOT_ID = os.environ.get("SO101_ROBOT_ID", "main_follower")   # LeRobot 馬達校正檔的名字
WEBCAM = os.environ.get("MINIPICK_WEBCAM", "")                 # 空字串 = 自動找；也可以填 /dev/video2(Linux)、編號 1(Windows)或名稱片段
# 自動找相機時優先用外接 webcam；名字含這些字的(筆電內建鏡頭)排最後
BUILTIN_CAMERA_WORDS = ("integrated", "internal", "built-in", "builtin", "facetime", "laptop",
                        "hd uvc webcam")
VIRTUAL_CAMERA_WORDS = ("virtual",)       # OBS Virtual Camera 之類的虛擬相機：排在內建鏡頭後面
WEBCAM_SIZE = (1920, 1080)

URDF_PATH = PKG_DIR / "assets" / "so101_new_calib.urdf"
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
ALL_MOTORS = ARM_JOINTS + ["gripper"]
PAN_AXIS_XY = (0.0388353, 0.0)       # shoulder_pan 轉軸在底座座標的位置(從 URDF)

# ── AprilTag ────────────────────────────────────────────────────────────
TAG_FAMILY = "tag36h11"
TABLE_TAG_ID = 0          # 桌面 tag：只接受這個 id 當桌面！
TABLE_TAG_SIZE_M = 0.080
EE_TAG_ID = 1             # 夾爪 tag：只有運動學 / 快捷校正用
EE_TAG_SIZE_M = 0.020

# ── ChArUco 內參校正板(跟原專題 camcali/charuco_calib.py 相同) ────────────
CHARUCO_SQUARES = (11, 8)
CHARUCO_SQUARE_M = 0.015
CHARUCO_MARKER_M = 0.011
CHARUCO_DICT = "DICT_4X4_50"
CHARUCO_LEGACY = True

# ── 視覺模型 ────────────────────────────────────────────────────────────
SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_s.yaml"
SAM2_CHECKPOINT = os.environ.get("MINIPICK_SAM2_CKPT", str(CHECKPOINT_DIR / "sam2.1_hiera_small.pt"))
SAM2_HF_ID = "facebook/sam2.1-hiera-small"        # 本地 checkpoint 不在時，改從 HuggingFace 載入
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
SAM2_POINTS_PER_SIDE = 32
SAM2_MAX_SIDE = 1536
MIN_MASK_FRAC = 0.0008     # 0.08% 畫面：螢光筆才不會被濾掉
MAX_MASK_FRAC = 0.60     # 再大的通常是桌面；中間的留給空間分析剔除

# ── 深度對齊 ────────────────────────────────────────────────────────────
TABLE_INLIER_M = 0.008      # 桌面擬合：離 tag 平面 ±8mm 才算桌面
ARM_ANCHOR_MAX_H = 0.08     # 手臂錨點只用離桌 8cm 以下的部分

# ── 空間分析 ────────────────────────────────────────────────────────────
FLAT_TOP_M = 0.006
MAX_FOOTPRINT_M = 0.35
MAX_DIST_FROM_BASE_M = 0.70
MIN_DIST_FROM_BASE_M = 0.10
STACK_CONTACT_M = 0.025
STACK_MIN_HEIGHT_GAP_M = 0.008
OVERLAP_CELL_M = 0.004
OVERLAP_MIN_CELLS = 15

# ── 夾爪 ────────────────────────────────────────────────────────────────
GRIPPER_MAX_GRASP_PCT = 55.0          # 超過約 55% 活動爪往後甩
GRIPPER_SIDE_CLEAR_M = 0.010          # 兩側間隙
GRIPPER_FIXED_EXTRA_M = 0.006         # 固定爪那側先多留
GRIPPER_FINGERTIP_REACH_M = 0.007     # 指尖超出 gripper_frame_link 原點的長度
GRIPPER_CLOSE_STEP_PCT = 0.5
GRIPPER_CLOSE_STEP_S = 0.04
GRIPPER_CONTACT_LAG_PCT = 2.5
GRIPPER_SQUEEZE_PCT = 5.0
GRIPPER_SLIP_PCT = 4.0
FINGER_BOX = (0.027, 0.026, 0.060)    # 單根手指的盒子(x 厚、y 寬、z 長)，防撞用
GRIPPER_BODY_BOX = (0.060, 0.050, 0.060)

# ── 夾取規劃 ────────────────────────────────────────────────────────────
ROI_MIN_RADIUS_M = 0.10              # ROI 的角離 pan 轉軸太近 = 壓到手臂底座(只提醒)
VERTICAL_REACH_M = 0.28               # 夾爪朝正下、指尖到桌面的極限(離 pan 轉軸)
TILTS_DEG = [0, 20, 40, 60]
FINGERTIP_MIN_ON_TABLE_M = 0.002
FINGERTIP_MIN_TILTED_M = 0.006
SUPPORT_EXTRA_M = 0.012               # 手指下面有撐著的物體：那個物體頂 + 這麼多
GRASP_DEPTH_FROM_TOP_M = 0.03         # 高的東西只包住頂端 3cm
SAFE_ABOVE_M = 0.05                   # 安全高度 = 附近最高 + 5cm
SAFE_MIN_M = 0.08
DESCENT_STEP_M = 0.005
LIFT_M = 0.08
CARRY_MIN_M = 0.15
CLEAR_MOVE_M = 0.02                   # 移動途中夾爪離物體
CLEAR_DESCENT_FINGER_M = 0.005
CLEAR_DESCENT_BODY_M = 0.010
LINK_TABLE_CLEAR_M = 0.02
IK_POS_TOL_M = 0.008
IK_ANGLE_TOL_DEG = 15.0

# ── 運動 ────────────────────────────────────────────────────────────────
SLOW_STEP_DEG = 6.0
STEP_DELAY_S = 0.08
# 夾取搬運速度倍率(網頁「夾取速度」)。1.0 = 上面的 6° / 0.08s。只用在執行夾取的搬運段，
# 垂直下降、上抬、夾爪閉合和所有校正(包含碰桌面)一律用原本的速度。
PICK_SPEED_DEFAULT = 1.0
PICK_SPEED_MIN = 0.5
PICK_SPEED_MAX = 2.5
FOLLOW_DENSE_STEP_DEG = 2.0
MAX_RELATIVE_TARGET_DEG = 8.0
# 承受重力的關節位置 P 增益(跟原專題 config.ARM_P_COEFFICIENT 一樣)。LeRobot 連線時的 configure()
# 會把全部馬達寫回 16，手臂往前伸時 elbow / shoulder 會下垂 2~3°、被當成「卡住」→ 連線後再寫回這幾個值。
ARM_P_COEFFICIENT = {"shoulder_lift": 32, "elbow_flex": 24, "wrist_roll": 32}
# 壓在別的物體上面的東西，頂部至少比下面那個的頂高這麼多(單眼深度常把疊在上面的盒子量得太矮)
STACKED_MIN_THICK_M = 0.02
# 小步走「沒進步」時差距在這個角度以內 = 重力下垂(P 控制沒有積分，伸長時差 0.5~2°)，當成到了繼續；
# 原專題 safety.interpolate_move 也是只印警告不中止。超過這個才當成被擋住。
SAG_TOL_DEG = 3.0
# 夾著東西搬運時的速度上限(速度滑桿再快也不超過；原專題搬運一律用慢速)
CARRY_SPEED_MAX = 1.0
# 移到下降起點(第 3 步)的途中，夾爪離其他物體 / 桌面至少要這麼遠
CLEAR_TRANSIT_M = 0.02
# 下降起點上面這一段(公尺)一定用原速沿夾取方向直線下來；快速搬運只到這段的頂端
APPROACH_MIN_M = 0.04
# wrist_roll 規劃時最多轉到 ±這麼多度(再過去手腕上的線會被扭到拉住，實測 -150° 就卡住)
WRIST_ROLL_MAX_DEG = 140.0
JAW_ALIGN_TOL_DEG = 5.0                # 夾取姿態的開合方向最多歪這麼多
WORKSPACE_MIN = (-0.30, -0.30, 0.0)
WORKSPACE_MAX = (0.35, 0.30, 0.35)

# ── 校正 ────────────────────────────────────────────────────────────────
QUICK_CALIB_MAX_NOISE_M = 0.003       # 快捷校正雜訊超過 3mm 不准存
TOUCH_STEP_M = 0.0005
TOUCH_LAG_M = 0.003
TOUCH_MAX_BELOW_M = 0.045


def ensure_dirs():
    for d in (CALIB_DIR, CAPTURE_DIR, RESULT_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
