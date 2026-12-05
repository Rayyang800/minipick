"""webcam 運動學校正(手眼校正 + 關節零點) 與 快捷校正。

符號(全部是剛體變換)：
  X = 底座 → 桌面 tag        (要解的：tag_to_base)
  Y = 夾爪座標系 → 夾爪 tag  (要解的：ee_tag_offset，夾爪 tag 實際貼在哪)
  M = 桌面 tag → 夾爪 tag    (照片量到的：M = camera_to_table⁻¹ · camera_to_ee)
  FK(q + δ)                  (手臂模型，δ = 關節零點偏移)
每一個姿態 i 都滿足：  X · Mᵢ = FK(qᵢ + δ) · Y

webcam 自動校正：手臂自己走 ~20 個姿態(待命附近 + 伸向桌面)，每個姿態拍 6 張取平均，
  用 Levenberg-Marquardt 同時解 X(6) + Y(6) + δ(shoulder_lift, elbow_flex, wrist_flex 3 個) = 15 個參數。
  實測：沒有 δ 時伸到桌面誤差 12mm，解出 δ 後 2mm。
快捷校正：相機或桌面被碰到時用。δ 與 Y 沿用，手臂停在待命姿態拍 12 張，
  每張 X = FK(q + δ) · Y · M⁻¹，取平均；各張的分散 > 3mm 不准存(畫面不穩或 tag 偵測跳動)。
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

from .. import config
from ..geometry import compose, invert

OFFSET_JOINTS = ["shoulder_lift", "elbow_flex", "wrist_flex"]
ROT_WEIGHT_M_PER_RAD = 0.05      # 1 rad 的方向誤差 ≈ 5cm(小 tag 的角度不準，權重壓低)
OFFSET_PRIOR_DEG = 8.0

# 待命姿態附近的取樣姿態(相對待命的角度差)，跟原專題同一組
POSE_DELTAS_DEG = [
    {}, {"wrist_roll": 30}, {"wrist_roll": 60}, {"wrist_roll": 90}, {"wrist_flex": 25}, {"wrist_flex": -25},
    {"wrist_flex": 25, "wrist_roll": 45}, {"wrist_flex": -25, "wrist_roll": 45},
    {"shoulder_pan": 15}, {"shoulder_pan": -15},
    {"shoulder_pan": 15, "wrist_flex": 15, "wrist_roll": 40}, {"shoulder_pan": -15, "wrist_flex": -15, "wrist_roll": 40},
    {"shoulder_lift": 15}, {"shoulder_lift": 15, "elbow_flex": -15},
    {"shoulder_lift": 25, "elbow_flex": -25, "wrist_flex": 20}, {"shoulder_lift": 20, "wrist_roll": 50},
    {"elbow_flex": -20, "wrist_roll": 70},
    {"shoulder_pan": 20, "shoulder_lift": 15, "wrist_flex": -20},
    {"shoulder_pan": -20, "shoulder_lift": 15, "wrist_flex": 20},
    {"shoulder_pan": 10, "elbow_flex": -15, "wrist_flex": 30, "wrist_roll": 20},
]


def compute_M(table_pose, ee_pose):
    """桌面 tag → 夾爪 tag(純視覺)。pose = (R, t)，P_cam = R·P_tag + t。"""
    return compose(*invert(*table_pose), *ee_pose)


def average_poses(Rs, ts):
    return Rot.from_matrix(np.asarray(Rs)).mean().as_matrix(), np.mean(ts, axis=0)


def offsets_vector(d3):
    v = np.zeros(5)
    for j, d in zip(OFFSET_JOINTS, d3):
        v[config.ARM_JOINTS.index(j)] = d
    return v


def _pack(X, Y, d3):
    return np.concatenate([Rot.from_matrix(X[0]).as_rotvec(), X[1], Rot.from_matrix(Y[0]).as_rotvec(), Y[1],
                           np.radians(d3)])


def _unpack(p):
    return ((Rot.from_rotvec(p[0:3]).as_matrix(), p[3:6]), (Rot.from_rotvec(p[6:9]).as_matrix(), p[9:12]),
            np.degrees(p[12:15]))


def residuals(p, chain, M_list, q_list):
    X, Y, d3 = _unpack(p)
    dv = offsets_vector(d3)
    out = []
    for M, q in zip(M_list, q_list):
        T = chain.fk(np.asarray(q)[:5] + dv)
        Rv, tv = compose(*X, *M)                         # 底座 → 夾爪 tag(相機那條路)
        Rf, tf = compose(T[:3, :3], T[:3, 3], *Y)        # 底座 → 夾爪 tag(手臂那條路)
        out.extend(tv - tf)
        out.extend(Rot.from_matrix(Rv @ Rf.T).as_rotvec() * ROT_WEIGHT_M_PER_RAD)
    out.extend(d3 / OFFSET_PRIOR_DEG * 0.001)            # 很弱的先驗：δ 通常只有幾度
    return np.array(out)


def initial_guess(chain, M_list, q_list, Y0=None):
    """Y 先猜「tag 貼在夾爪側面」(原專題的安裝方式)，用第一筆資料反推 X。"""
    if Y0 is None:
        Y0 = (np.array([[0, 0, -1.0], [0, -1.0, 0], [-1.0, 0, 0]]), np.array([0.03, 0.0, -0.075]))
    T = chain.fk(np.asarray(q_list[0])[:5])
    X0 = compose(*compose(T[:3, :3], T[:3, 3], *Y0), *invert(*M_list[0]))
    return X0, Y0


def solve_kinematic(chain, M_list, q_list, X0=None, Y0=None):
    if X0 is None:
        X0, Y0 = initial_guess(chain, M_list, q_list, Y0)
    r = least_squares(residuals, _pack(X0, Y0, np.zeros(3)), args=(chain, M_list, q_list), method="lm",
                      max_nfev=4000)
    X, Y, d3 = _unpack(r.x)
    res = residuals(r.x, chain, M_list, q_list)[:-3].reshape(-1, 6)
    pos_mm = np.linalg.norm(res[:, :3], axis=1) * 1000
    try:
        cov = np.linalg.inv(r.jac.T @ r.jac) * (np.sum(r.fun ** 2) / max(1, len(r.fun) - len(r.x)))
        sig = np.degrees(np.sqrt(np.clip(np.diag(cov)[12:15], 0, None)))
    except np.linalg.LinAlgError:
        sig = np.full(3, np.nan)
    return {"X": X, "Y": Y, "offsets_deg": dict(zip(OFFSET_JOINTS, d3.tolist())),
            "sigma_offsets_deg": dict(zip(OFFSET_JOINTS, sig.tolist())),
            "per_pose_pos_mm": pos_mm.tolist(), "rmse_pos_mm": float(np.sqrt(np.mean(pos_mm ** 2)))}


# ── 快捷校正 ────────────────────────────────────────────────────────────────
def solve_quick(arm, q_motor, frames, Y):
    """frames = [(table_pose, ee_pose), ...]。arm.fk_raw 已含 δ。回傳 (X, 分散 mm, 桌面傾角 deg)。"""
    T = arm.fk_raw(q_motor)
    BY = compose(T[:3, :3], T[:3, 3], *Y)
    Xs = [compose(*BY, *invert(*compute_M(tp, ep))) for tp, ep in frames]
    X = average_poses([x[0] for x in Xs], [x[1] for x in Xs])
    return X, spread_mm(Xs, X), table_tilt_deg(X)


WORKSPACE_PROBE_XY = [(0.20, 0.0), (0.24, 0.10), (0.24, -0.10), (0.16, 0.12)]


def spread_mm(Xs, X):
    """同一個桌面點用各張的 X 換到底座，位置的標準差(雜訊)。"""
    R, t = X
    n = R[:, 2]
    sd = []
    for x, y in WORKSPACE_PROBE_XY:
        p = np.array([x, y, t[2] - (n[0] * (x - t[0]) + n[1] * (y - t[1])) / n[2]])
        p_tag = R.T @ (p - t)
        q = np.array([Ri @ p_tag + ti for Ri, ti in Xs])
        sd.append(np.sqrt(np.mean(np.sum((q - q.mean(0)) ** 2, axis=1))))
    return float(np.max(sd) * 1000)


def table_tilt_deg(X):
    return float(np.degrees(np.arccos(np.clip(abs(X[0][2, 2]), 0, 1))))


def self_test(seed=3, noise_pos=0.0015, d_true=(3.0, -2.5, 4.0)):
    """合成資料測試：已知 X、Y、δ → 產生量測 → 解回來，看誤差。python -m minipick.calib.handeye"""
    from ..kinematics import URDFChain
    rng = np.random.default_rng(seed)
    chain = URDFChain()
    X = (Rot.from_euler("xyz", [180, 1.5, 95], degrees=True).as_matrix(), np.array([0.02, 0.10, -0.005]))
    Y = (np.array([[0, 0, -1.0], [0, -1.0, 0], [-1.0, 0, 0]]) @ Rot.from_euler("z", 4, degrees=True).as_matrix(),
         np.array([0.029, -0.001, -0.076]))
    home = np.array([0, -58, 59.5, -19, -101.0])
    dv = offsets_vector(d_true)
    q_list, M_list = [], []
    for d in POSE_DELTAS_DEG + [{"shoulder_lift": 40, "elbow_flex": -40, "wrist_flex": 40}] * 4:
        q = home.copy()
        for j, v in d.items():
            q[config.ARM_JOINTS.index(j)] += v
        q += rng.normal(0, 3, 5) * (len(q_list) >= len(POSE_DELTAS_DEG))
        T = chain.fk(q + dv)
        M = compose(*invert(*X), *compose(T[:3, :3], T[:3, 3], *Y))
        M = (M[0] @ Rot.from_rotvec(rng.normal(0, 0.01, 3)).as_matrix(), M[1] + rng.normal(0, noise_pos, 3))
        q_list.append(q)
        M_list.append(M)
    r = solve_kinematic(chain, M_list, q_list)
    print("真值 δ =", d_true, " 解出 δ =", {k: round(v, 2) for k, v in r["offsets_deg"].items()})
    print(f"X 平移誤差 {np.linalg.norm(r['X'][1] - X[1]) * 1000:.1f}mm，殘差 RMSE {r['rmse_pos_mm']:.2f}mm")
    return r


if __name__ == "__main__":
    self_test()
