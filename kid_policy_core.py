"""
kid_policy_core.py — 不依賴 ROS2 的「純計算核心」(numpy + onnxruntime)

對應的訓練: logs/rsl_rl/kid2026/2026-12-09_14-07-52 (policy.onnx = exported/policy.onnx = model_1000.pt)
所有常數照那次的 params/env.yaml 的 kid_contract (= contract.py)。

一個控制週期 (50 Hz, 第 k 步):
  1. 步態時鐘: 站立模式 → 相位凍結在 STAND_PHASE；否則 φ = (k % 30) / 30         [gait_clock.py _phase]
  2. 每一項觀測各自存最近 5 步 (最舊在前)，依順序串成 48 × 5 = 240 維              [contract.py, CircularBuffer]
  3. ONNX policy (內含 obs normalizer)                                             [已對 exported/policy.pt 驗證, 差 6e-7]
  4. q_target = Q_STAND + 0.25 × a  (沒有 tanh、沒有 clip)                          [JointPositionAction use_default_offset]
  5. k += 1
  6. TickMapper.q_to_ticks()

座標: base_link (= IMU 所在的 WaistLink，URDF rpy=0、腰固定 0) 前 = +X、左 = +Y、上 = +Z
速度指令: [vx 前+, vy 左+, wz 左轉+]
"""
import numpy as np
import onnxruntime as ort

# ---------------------------------------------------------------------------
# 訓練約定 (env.yaml kid_contract)
# ---------------------------------------------------------------------------
POLICY_DT = 0.02                    # sim.dt 0.0025 × decimation 8
LEG_JOINTS = [
    "Lhip_jointJoint", "LassJoint", "LthightJoint", "LcalvesJoint", "LankleJoint", "Lsoles_of_feetJoint",
    "Rhip_jointJoint", "RassJoint", "RthightJoint", "RcalvesJoint", "RankleJoint", "Rsoles_of_feetJoint",
]
Q_STAND = np.array([0.0, -0.0085, -0.5735131044230968, 1.1470262088461936, -0.5735131044230968, 0.0085,
                    0.0, 0.0085, -0.5735131044230968, 1.1470262088461936, -0.5735131044230968, -0.0085],
                   dtype=np.float32)
ACTION_SCALE = 0.25
GAIT_PERIOD = 0.60
GAIT_STEPS = int(round(GAIT_PERIOD / POLICY_DT))   # 30
STANCE_RATIO = 0.55                                # 每隻腳: 相位 < 0.55 支撐, 其餘擺動
STAND_PHASE = 0.025
STAND_VEL_THRESH = 0.064
STAND_ANG_THRESH = 0.10
HISTORY_LENGTH = 5
OBS_TERMS = [("base_ang_vel", 3), ("projected_gravity", 3), ("velocity_commands", 3),
             ("joint_pos", 12), ("joint_vel", 12), ("actions", 12), ("gait_phase", 2), ("standing_mode", 1)]
OBS_DIM_ONE = sum(n for _, n in OBS_TERMS)         # 48
OBS_DIM = OBS_DIM_ONE * HISTORY_LENGTH             # 240

# 目標角安全夾限: URDF 極限的中點 ± 0.9 × 半寬 (env.yaml soft_joint_pos_limit_factor 0.9)  [kidurdf.urdf]
_URDF_LIMITS = [(-0.8383, 0.4211), (-0.3137, 0.3137), (-2.0501, 0.6481), (-1.6390, 2.3171), (-1.6452, 1.8201),
                (-1.0807, 1.0807),
                (-0.4211, 0.8506), (-0.3137, 0.3137), (-2.0532, 0.6450), (-1.6390, 2.3171), (-1.6452, 1.8201),
                (-1.0807, 1.0807)]
_mid = np.array([(lo + hi) / 2 for lo, hi in _URDF_LIMITS])
_half = np.array([(hi - lo) / 2 for lo, hi in _URDF_LIMITS]) * 0.9
Q_MIN = (_mid - _half).astype(np.float32)
Q_MAX = (_mid + _half).astype(np.float32)

# ---------------------------------------------------------------------------
# 馬達
# ---------------------------------------------------------------------------
# 第 j 個關節 → 馬達 ID ([yaw, roll, hip, knee, ankle, ankle_roll] × 左右)        [Inverse_kinematic.py]
LEG_MOTOR_IDS = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
WAIST_ID = 9    # policy 不控制，固定在 STAND_GP[9]
# tick = ZERO + DIR × S × TPR × q_isaac。kidurdf 的 S 全部是 +1 (= rl_deploy/joint_map.py: tick = 2048 + DIR×TPR×q)
#   舊版 [+1,-1,+1,+1,+1,-1, -1,+1,+1,+1,+1,+1] 是舊 USD (前方 +Y、yaw/roll 左右軸反平行) 的，
#   用在 kidurdf 會讓 左髖 roll(11)、左踝 roll(15)、右髖 yaw(16) 反向 → 步態左右不鏡像。
#   2026-12-08 用 RobotViewer.html 的 URDF + DIR 核對: 全部 +1 時 12 顆轉軸都跟訓練一致。
IK_SIGN = np.ones(12, dtype=np.float32)
TPR = 4096.0 / (2.0 * np.pi)


# ===========================================================================
# 1. 步態時鐘 / 站立模式                                                     [gait_clock.py]
# ===========================================================================
def is_standing(cmd, march=False):
    """|v_xy| < 0.064 且 |wz| < 0.1 → 站立；march=True (原地踏步) 不算站立。"""
    cmd = np.asarray(cmd, np.float64)
    dead = np.linalg.norm(cmd[:2]) < STAND_VEL_THRESH and abs(cmd[2]) < STAND_ANG_THRESH
    return bool(dead and not march)


def gait_phase(k, standing):
    """k = reset 之後已經走了幾個 policy step (= Isaac 的 episode_length_buf)，用整數取餘數。"""
    return np.float32(STAND_PHASE) if standing else np.float32((k % GAIT_STEPS) / GAIT_STEPS)


# ===========================================================================
# 2. 姿態 → projected_gravity
# ===========================================================================
def quat_rotate_inverse(q_wxyz, v):
    """世界向量 v 轉到機身座標 (與 Isaac Lab 相同定義)。"""
    w, x, y, z = q_wxyz
    q_vec = np.array([x, y, z])
    a = v * (2.0 * w * w - 1.0)
    b = np.cross(q_vec, v) * w * 2.0
    c = q_vec * np.dot(q_vec, v) * 2.0
    return a - b + c


# ===========================================================================
# 3. Policy (觀測歷史 + 推論 + action 解碼)
# ===========================================================================
class KidPolicy:
    def __init__(self, onnx_path):
        self.sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        if list(inp.shape) != [1, OBS_DIM]:
            raise ValueError(f"ONNX 輸入是 {inp.shape}，這份程式需要 [1, {OBS_DIM}] (48 × 5)")
        self.in_name = inp.name
        self.q_stand = Q_STAND
        self.reset()

    def reset(self):
        """對應 Isaac reset: 步數歸零、last_action 歸零、歷史清空 (下一筆會填滿 5 格)。"""
        self.k = 0
        self.last_action = np.zeros(12, np.float32)
        self.hist = None

    def _push(self, terms):
        if self.hist is None:   # Isaac CircularBuffer: reset 後第一筆把整條歷史填滿
            self.hist = {n: np.repeat(terms[n][None], HISTORY_LENGTH, axis=0) for n, _ in OBS_TERMS}
        else:
            for n, _ in OBS_TERMS:
                self.hist[n] = np.concatenate([self.hist[n][1:], terms[n][None]], axis=0)   # 最舊在前

    def step(self, cmd, ang_vel, gravity_b, q_leg, dq_leg, march=False):
        """
        cmd       : [vx 前+, vy 左+, wz 左轉+]
        ang_vel   : 角速度 (base 座標, rad/s)
        gravity_b : 重力單位向量 (base 座標)，站直 = [0, 0, -1]
        q_leg     : 12 個腿關節角度 (Isaac 慣例, rad)
        dq_leg    : 12 個腿關節角速度 (rad/s)
        回傳 q_target (12, Isaac 慣例, rad，未夾限) 與除錯資訊
        """
        cmd = np.asarray(cmd, np.float32)
        standing = is_standing(cmd, march)
        phi = gait_phase(self.k, standing)
        terms = {
            "base_ang_vel": np.asarray(ang_vel, np.float32),
            "projected_gravity": np.asarray(gravity_b, np.float32),
            "velocity_commands": cmd,
            "joint_pos": np.asarray(q_leg, np.float32) - Q_STAND,
            "joint_vel": np.asarray(dq_leg, np.float32),
            "actions": self.last_action,                           # 上一步的原始輸出
            "gait_phase": np.array([np.sin(2 * np.pi * phi), np.cos(2 * np.pi * phi)], np.float32),
            "standing_mode": np.array([1.0 if standing else 0.0], np.float32),
        }
        for n, d in OBS_TERMS:
            assert terms[n].shape == (d,), f"{n}: 期望 {d} 維, 拿到 {terms[n].shape}"
        self._push(terms)
        obs = np.concatenate([self.hist[n].reshape(-1) for n, _ in OBS_TERMS])[None, :].astype(np.float32)

        a = self.sess.run(None, {self.in_name: obs})[0][0].astype(np.float32)   # ONNX 內含正規化
        q_target = Q_STAND + ACTION_SCALE * a

        self.last_action = a
        info = dict(k=self.k, phase=float(phi), standing=standing, action=a, obs=obs[0])
        self.k += 1
        return q_target, info


# ===========================================================================
# 4. 角度 ⇄ 刻度 (零點錨點)
#
#   tick = ZERO_TICKS[id] + DIR[id] × S[j] × TPR × q_isaac
#   ZERO_TICKS = Isaac 0 rad (URDF 零點 = 腿全直、腳掌水平、腳尖朝前，已用 URDF FK 確認) 時的實機刻度
#   全部 2048 = 雙腿全直，已在實機量測確認 (2026-12-09)
# ===========================================================================
ZERO_TICKS = {m: 2048 for m in LEG_MOTOR_IDS}


class TickMapper:
    def __init__(self, anchor_ticks, dir_map, q_anchor=np.zeros(12), ik_sign=IK_SIGN):
        self.base = np.array([anchor_ticks[m] for m in LEG_MOTOR_IDS], np.float64)
        self.gain = np.array([dir_map[m] for m in LEG_MOTOR_IDS], np.float64) * ik_sign * TPR
        self.q_anchor = np.asarray(q_anchor, np.float64)

    def q_to_ticks(self, q_isaac):
        delta = self.gain * (np.asarray(q_isaac, np.float64) - self.q_anchor)
        return {m: int((int(b) + int(round(dv))) % 4096)
                for m, b, dv in zip(LEG_MOTOR_IDS, self.base, delta)}

    def ticks_to_q(self, ticks):
        """馬達回讀 → Isaac 角度 (處理 4096 繞圈)。"""
        raw = np.array([ticks[m] for m in LEG_MOTOR_IDS], np.float64)
        d = (raw - self.base + 2048) % 4096 - 2048
        safe = np.where(self.gain != 0, self.gain, 1.0)
        q = np.where(self.gain != 0, self.q_anchor + d / safe, self.q_anchor)
        return q.astype(np.float32)


# ===========================================================================
# 5. IMU → (base_ang_vel, projected_gravity)
#
#   IMU msg: quat_w/x/y/z (相對歸零姿態), acc_x/y/z (g), gyr_x/y/z (deg/s)，都是「感測器座標」
#   policy 要的: base 座標 (前 = +X, 左 = +Y, 上 = +Z)
#
#   imu_axes: 感測器的 x, y, z 軸各自指向 base 的哪個方向，例如
#       "x,y,z"   = 感測器軸跟 base 一樣 (感測器 x 朝前、y 朝左、z 朝上)
#       "y,-x,z"  = 感測器 x 朝 base 的 +y (左)，感測器 y 朝 base 的 -x (後)
#   檢查: 機器人往前傾 → 重力 x 變正；往左傾 → 重力 y 變正；從上往下看逆時針轉 → 角速度 z 為正
# ===========================================================================
_AXIS = {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}


def parse_imu_axes(s):
    """把 "y,-x,z" 轉成旋轉矩陣 R (v_base = R @ v_sensor)，並檢查是合法的右手座標旋轉。"""
    toks = [t.strip().lower() for t in s.split(",")]
    if len(toks) != 3:
        raise ValueError(f"imu_axes 要 3 個軸，例如 \"x,y,z\"，拿到 {s!r}")
    cols = []
    for t in toks:
        sign = -1.0 if t.startswith("-") else 1.0
        name = t.lstrip("+-")
        if name not in _AXIS:
            raise ValueError(f"imu_axes 只能用 x/y/z (可加負號)，拿到 {t!r}")
        cols.append(sign * _AXIS[name])
    R = np.stack(cols, axis=1)
    if not np.isclose(np.linalg.det(R), 1.0):
        raise ValueError(f"imu_axes={s!r} 不是右手座標 (det={np.linalg.det(R):+.0f})，有一個軸的正負號錯了")
    return R


class ImuAdapter:
    def __init__(self, imu_axes):
        self.R = parse_imu_axes(imu_axes)
        # 假設 IMU 歸零時機器人是站直的 → 歸零那刻重力在感測器座標 = R^T @ [0,0,-1]
        self.g_sensor0 = self.R.T @ np.array([0.0, 0.0, -1.0])

    def ang_vel(self, gyr_deg):
        """deg/s (感測器) → rad/s (base)"""
        return (self.R @ np.radians(np.asarray(gyr_deg, np.float64))).astype(np.float32)

    def gravity_from_quat(self, quat_wxyz):
        """用相對歸零姿態的四元數算重力方向 (base)。"""
        q = np.asarray(quat_wxyz, np.float64)
        q = q / np.linalg.norm(q)
        g_s = quat_rotate_inverse(q, self.g_sensor0)
        return (self.R @ g_s).astype(np.float32)

    def gravity_from_acc(self, acc_g):
        """用加速度計算重力方向 (base)。走路時會混入身體加速度，只建議拿來交叉比對。"""
        a = np.asarray(acc_g, np.float64)
        n = np.linalg.norm(a)
        if n < 1e-6:
            return np.array([0, 0, -1], np.float32)
        return (self.R @ (-a / n)).astype(np.float32)
