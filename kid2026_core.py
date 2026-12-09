# -*- coding: utf-8 -*-
"""
kid2026_core.py — KID2026 walking policy 的計算核心（不依賴 ROS2，只用 numpy + onnxruntime）

對應的訓練 run : logs/rsl_rl/kid2026/2026-12-09_14-07-52  (exported/policy.onnx, md5 fe639fc7…)
所有常數都從那個 run 的 params/env.yaml 抄出來，每一行後面的 [ ] 標註出處。

這個檔案分成六塊，每一塊做一件事：
  1. 訓練設定        : 關節順序、預設站姿、action scale、觀測格式 … 必須跟 Isaac Lab 完全一樣
  2. 步態時鐘        : 算觀測裡的 gait_phase (2 維) 和 standing_mode (1 維)
  3. 觀測歷史        : 照 Isaac Lab 的 CircularBuffer 把 5 幀觀測疊成 240 維
  4. Policy          : 讀 ONNX (或 model_xxx.pt)，輸入 240 維觀測、輸出 12 維 action
  5. 刻度換算        : Isaac 關節角 (rad) ⇄ Dynamixel 馬達刻度
  6. IMU 換算        : IMU 的 yaw/pitch/roll → 觀測的 base_ang_vel、projected_gravity
最後的 Kid2026Controller 把 2~4 串起來：給它感測值，它回傳下一步的目標角。
"""
import math

import numpy as np

# =====================================================================================
# 1. 訓練設定 (必須跟 Isaac Lab 一模一樣，改了 policy 就會看到它沒看過的輸入)
# =====================================================================================
POLICY_DT = 0.02                    # sim.dt 0.0025 × decimation 8 = 每 20 ms 跑一次 policy   [env.yaml]

# policy 的 12 個關節，順序 = action 的順序 = joint_pos / joint_vel 觀測的順序
# (env.yaml 的 actions.joint_pos 和 observations 都是 preserve_order: true，所以就是這個列表的順序)
LEG_JOINT_NAMES = [
    "Lhip_jointJoint", "LassJoint", "LthightJoint", "LcalvesJoint", "LankleJoint", "Lsoles_of_feetJoint",
    "Rhip_jointJoint", "RassJoint", "RthightJoint", "RcalvesJoint", "RankleJoint", "Rsoles_of_feetJoint",
]

# 預設站姿 = init_state.joint_pos。目標角 = Q_STAND + ACTION_SCALE × action  (use_default_offset: true)
#                  hip_yaw  hip_roll  thigh       calves     ankle      ankle_roll
Q_STAND = np.array([0.0, -0.0085, -0.5735131044230968, 1.1470262088461936, -0.5735131044230968, 0.0085,
                    0.0, 0.0085, -0.5735131044230968, 1.1470262088461936, -0.5735131044230968, -0.0085], dtype=np.float32)
ACTION_SCALE = 0.25                                                                        # [env.yaml actions]

# policy 觀測：8 個項目，每項各自保留最近 5 幀 → 48 × 5 = 240 維
HISTORY_LENGTH = 5                                                                         # [env.yaml observations.policy]
OBS_TERMS = [                       # (名稱, 維度)，順序就是 env.yaml 裡 policy 群組的順序
    ("base_ang_vel", 3),            # 機身角速度 (機身座標, rad/s)               ← IMU 陀螺儀
    ("projected_gravity", 3),       # 重力方向 (機身座標, 單位向量；站直 = 0,0,-1) ← IMU 姿態
    ("velocity_commands", 3),       # 速度指令 [vx, vy, wz]
    ("joint_pos", 12),              # 關節角 − Q_STAND                           ← 馬達回讀
    ("joint_vel", 12),              # 關節角速度                                 ← 馬達回讀
    ("actions", 12),                # 上一步的 action (未乘 scale 的原始輸出)
    ("gait_phase", 2),              # [sin 2πp, cos 2πp]
    ("standing_mode", 1),           # 1 = 站立模式, 0 = 走路
]
OBS_DIM_ONE = sum(n for _, n in OBS_TERMS)          # 48
OBS_DIM = OBS_DIM_ONE * HISTORY_LENGTH              # 240

# 速度指令的方向：新 kid.usd 的「前進」是機身 +x 軸 (y = 左)                   [env.yaml kid_contract FORWARD_AXIS: 0]
FORWARD_AXIS = 0
CMD_RANGE = {"vx": (-0.3, 0.5), "vy": (-0.2, 0.2), "wz": (-1.0, 1.0)}                 # [env.yaml commands]

# =====================================================================================
# 2. 步態時鐘                                                         [env.yaml kid_contract]
# =====================================================================================
GAIT_PERIOD = 0.6           # 一個完整步態週期 (左右各一步)，每 0.3 s 換一次腳
#   ★ 一定要等於部署那份 policy 的 run 的 params/env.yaml → kid_contract.GAIT_PERIOD。
#     2026-10-21：policy.onnx (md5 baac697e…) = run 2026-10-20_20-53-08，GAIT_PERIOD = 0.6。
#     之前這裡是 0.8，實機 log 的步態週期量到 0.80 s，policy 卻是用 0.6 s 的節奏訓練的。
#     2026-12-09：policy.onnx (md5 fe639fc7…) = run 2026-12-09_14-07-52，GAIT_PERIOD 仍是 0.6。
GAIT_OFFSET = 0.5           # 右腳相位 = 左腳相位 + 0.5
STANCE_RATIO = 0.55         # 該腳相位 < 0.55 = 支撐期，>= 0.55 = 擺動期
STAND_PHASE = 0.025         # 站立模式時相位凍結在這裡 (雙腳支撐)
STAND_VEL_THRESH = 0.064    # |(vx, vy)| < 0.064 m/s
STAND_ANG_THRESH = 0.1      # 而且 |wz| < 0.1 rad/s → 站立模式


STEPS_PER_PERIOD = int(round(GAIT_PERIOD / POLICY_DT))   # 0.6 / 0.02 = 30 步一個週期


def gait_clock(k, cmd, march=False):
    """回傳 (相位 p ∈ [0,1), 是否站立模式)。照 gait_clock.py 的 _phase() / is_standing()：

    p = (episode_length_buf % 30) / 30           ← 整數取餘數，第 30 步剛好回到 0
    指令在死區內 (|(vx,vy)| < 0.064 且 |wz| < 0.1) → 站立模式，p 凍結在 STAND_PHASE = 0.025
    k = 從 policy 開始算第幾步 (= Isaac 的 episode_length_buf；Isaac 在算第 k 步的觀測時，它剛好等於 k)
    用 float32 計算，跟 Isaac Lab (torch 預設 float32) 一樣。
    march = True：原地踏步 (2026-10-22，= Isaac motion_command 的 "march" 模式)。指令在死區內也不算站立
                  → 相位照跑、standing_mode = 0，policy 會兩腳輪流抬、停在原地。
                  ⚠️ policy 要是用有 march 模式的 run 訓練的 (2026-10-22 以後)，舊的 policy 沒看過這個組合。
    """
    p = np.float32(int(k) % STEPS_PER_PERIOD) / np.float32(STEPS_PER_PERIOD)
    c = np.asarray(cmd, dtype=np.float32)
    standing = bool(np.linalg.norm(c[:2]) < STAND_VEL_THRESH and abs(float(c[2])) < STAND_ANG_THRESH)
    standing = standing and not march
    if standing:
        p = np.float32(STAND_PHASE)
    return np.float32(p), standing


def swing_leg(p):
    """這個相位下哪隻腳在擺動 (只給 log 用)：左腳相位 p，右腳 (p + 0.5) % 1，相位 >= 0.55 為擺動。"""
    if p >= STANCE_RATIO:
        return "L"
    if (p + GAIT_OFFSET) % 1.0 >= STANCE_RATIO:
        return "R"
    return "-"      # 雙腳支撐


# =====================================================================================
# 3. 觀測歷史 (照 Isaac Lab v2.3.2 的 ObservationManager + CircularBuffer)
# =====================================================================================
class ObsHistory:
    """Isaac Lab 的做法：
       - 每個觀測項目「各自」有一個長度 5 的環形緩衝
       - 每項攤平成 [最舊, ..., 最新] (5 × 該項維度)，再依 OBS_TERMS 的順序串起來
         → [ang_vel(t-4..t) 15 維, gravity(t-4..t) 15 維, cmd 15 維, joint_pos 60 維, ...]
       - reset 後第一次 push 時，5 格全部填成這一幀 (不是補 0)
    """

    def __init__(self):
        self.buf = {name: np.zeros((HISTORY_LENGTH, n), np.float32) for name, n in OBS_TERMS}
        self.empty = True

    def reset(self):
        self.empty = True

    def push(self, terms):
        """terms: {名稱: 這一幀的值}。回傳 240 維的觀測 (float32)。"""
        for name, n in OBS_TERMS:
            x = np.asarray(terms[name], np.float32).reshape(n)
            if self.empty:
                self.buf[name][:] = x                                   # 第一次: 全部填滿
            else:
                self.buf[name] = np.roll(self.buf[name], -1, axis=0)    # 往前推一格，最舊的丟掉
                self.buf[name][-1] = x                                  # 最新的放最後
        self.empty = False
        return np.concatenate([self.buf[name].reshape(-1) for name, _ in OBS_TERMS]).astype(np.float32)


# =====================================================================================
# 4. Policy (ONNX 或 RSL-RL 的 model_xxx.pt)
# =====================================================================================
class Policy:
    """policy(obs[240]) → action[12]。

    - .onnx : play.py 匯出的 exported/policy.onnx，裡面已經包含觀測正規化 (obs_normalizer)
    - .pt   : RSL-RL 的 checkpoint (model_100.pt …)。用 actor_state_dict 自己做前向：
              正規化 (x − mean) / (std + 0.01) → Linear-ELU ×3 → Linear。只需要 torch 來讀檔。
    兩者對 model_100 的輸出差異 < 1e-5 (見測試)。輸出是高斯分佈的平均值 (= play.py 的確定性 action)。
    """

    def __init__(self, path):
        self.path = path
        if path.endswith(".onnx"):
            import onnxruntime as ort
            self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            inp = self.sess.get_inputs()[0]
            if list(inp.shape) != [1, OBS_DIM]:
                raise ValueError(f"ONNX 輸入是 {inp.shape}，這份程式需要 [1, {OBS_DIM}]")
            self.in_name = inp.name
            self.kind = "onnx"
        elif path.endswith(".pt"):
            import torch
            sd = torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"]
            g = lambda k: sd[k].detach().cpu().numpy().astype(np.float64)
            self.mean = g("obs_normalizer._mean").reshape(-1)
            self.std = g("obs_normalizer._std").reshape(-1)
            self.layers = [(g(f"mlp.{i}.weight"), g(f"mlp.{i}.bias")) for i in (0, 2, 4, 6)]
            if self.mean.shape[0] != OBS_DIM:
                raise ValueError(f"checkpoint 觀測維度是 {self.mean.shape[0]}，這份程式需要 {OBS_DIM}")
            self.kind = "pt"
        else:
            raise ValueError(f"不認得的模型格式: {path} (要 .onnx 或 .pt)")

    def __call__(self, obs):
        obs = np.asarray(obs, np.float32).reshape(1, OBS_DIM)
        if self.kind == "onnx":
            return self.sess.run(None, {self.in_name: obs})[0].reshape(12).astype(np.float32)
        h = (obs.astype(np.float64).reshape(-1) - self.mean) / (self.std + 0.01)
        for i, (w, b) in enumerate(self.layers):
            h = h @ w.T + b
            if i < 3:
                h = np.where(h > 0, h, np.expm1(h))      # ELU
        return h.astype(np.float32)


# =====================================================================================
# 5. 刻度換算：Isaac 關節角 (rad) ⇄ Dynamixel 刻度
# =====================================================================================
# ★ 2026-10-21 改成「零點錨點」：
#   tick = ZERO_TICKS[id] + DIR[id] × SIGN[j] × TPR × q[j]
#   q   = (tick − ZERO_TICKS[id]) / (DIR[id] × SIGN[j] × TPR)
#   - ZERO_TICKS : 這個關節在 Isaac / URDF 的 0 rad 時，實機的刻度。
#                  Isaac 的 0 rad = 腿全直、腳掌水平、腳尖朝前 (Q_STAND 就是從這個姿勢推出來的)。
#                  ★ 要在實機上量：python3 calib_zero.py (見那支程式的說明)
#   - DIR        : 馬達安裝方向 (Parameter.py)
#   - SIGN       : IK 角度 → Isaac 角度的正負號 (joint_map.py)
#   站姿刻度不再手調，而是算出來的：STAND_TICKS = ZERO_TICKS + DIR × SIGN × TPR × Q_STAND。
#
# 為什麼改：舊版用「手調的理想站姿刻度 ↔ Q_STAND」當錨點，等於假設手調的站姿「剛好」就是 Q_STAND。
#   只要手調的站姿跟 Q_STAND 差幾度 (例如膝蓋多彎一點)，policy 的每一個目標角和每一筆觀測都會差同樣的幾度，
#   policy 沒在模擬裡看過這種固定偏差 (訓練只隨機 ±1°)。
#   零點是「腿全直」這種好對齊的姿勢，量一次就好，站姿和所有動作都從它推出來，模擬和實機用同一個零點。
TPR = 4096.0 / (2.0 * math.pi)      # 1 rad = 651.9 刻度 (1 刻度 = 0.088°)
WAIST_ID = 9                        # 腰：這份 policy 不控制，固定在 WAIST_TICK
WAIST_TICK = 2048
LEG_MOTOR_IDS = [10, 11, 12, 13, 14, 15,      # 左: hip_yaw, hip_roll, thigh, calves, ankle, ankle_roll
                 16, 17, 18, 19, 20, 21]      # 右: 同上 (順序跟 LEG_JOINT_NAMES 一一對應)
ALL_IDS = [WAIST_ID] + LEG_MOTOR_IDS
DIR = {10: 1, 11: 1, 12: 1, 13: 1, 14: -1, 15: -1,
       16: 1, 17: 1, 18: -1, 19: -1, 20: 1, 21: -1}                                    # [Parameter.py]
SIGN = [-1, +1, +1, +1, +1, +1,
        -1, +1, +1, +1, +1, +1]                                                        # [joint_map.py]
TICK_MIN, TICK_MAX = 0, 4095

# ★ 零點刻度 (Isaac 0 rad 時的實機刻度)。量好之後把 calib_zero.py 印出來的那一行整個貼過來取代。
#   2026-12-09：使用者確認實機全部 2048 = 雙腿全直 (= Isaac 0 rad)，所以零點全部用 2048。
#   (舊的手調站姿 STAND_TICKS_HAND_TUNED 跟由 2048 算出的 STAND_TICKS 差最多約 90 刻度 ≈ 8°，舊站姿蹲得比 Q_STAND 低)
ZERO_TICKS = {10: 2048, 11: 2048, 12: 2048, 13: 2048, 14: 2048, 15: 2048,
              16: 2048, 17: 2048, 18: 2048, 19: 2048, 20: 2048, 21: 2048}   # [實機 2048 = 雙腿全直]

# 舊資料，程式沒有用到，只留紀錄：
STAND_TICKS_HAND_TUNED = {10: 2044, 11: 2030, 12: 1592, 13: 2748, 14: 2377, 15: 2009,
                          16: 2065, 17: 2039, 18: 2512, 19: 1327, 20: 1714, 21: 2051}  # [2026-10-07 手調的理想站姿]
STAND_GP = {9: 2048, 10: 2066, 11: 2001, 12: 1647, 13: 2712, 14: 2406, 15: 2004,
            16: 2039, 17: 1950, 18: 2501, 19: 1364, 20: 1652, 21: 2060}               # [Parameter.py]


class TickMapper:
    def __init__(self, zero_ticks=ZERO_TICKS, dir_map=DIR, sign=SIGN, waist_tick=WAIST_TICK):
        self.base = np.array([zero_ticks[m] for m in LEG_MOTOR_IDS], np.float64)   # q = 0 時的刻度
        self.gain = np.array([dir_map[m] * sign[j] for j, m in enumerate(LEG_MOTOR_IDS)], np.float64)
        self.waist = int(waist_tick)

    def q_to_ticks(self, q):
        """12 個 Isaac 關節角 → {馬達ID: 刻度(int)}，包含固定不動的腰 (ID 9)。"""
        t = self.base + self.gain * TPR * np.asarray(q, np.float64)
        t = np.clip(np.rint(t), TICK_MIN, TICK_MAX).astype(int)
        out = {WAIST_ID: self.waist}
        out.update({m: int(t[j]) for j, m in enumerate(LEG_MOTOR_IDS)})
        return out

    def ticks_to_q(self, ticks):
        """{馬達ID: 刻度} → 12 個 Isaac 關節角 (/joint_states 回讀用)。"""
        t = np.array([ticks[m] for m in LEG_MOTOR_IDS], np.float64)
        return ((t - self.base) / (self.gain * TPR)).astype(np.float32)


# 站姿刻度 = Q_STAND 換成刻度 (HOLD 階段送的、log 和 plot_ticks.py 畫虛線用的)。由 ZERO_TICKS 算出來，不要手改。
STAND_TICKS = {m: t for m, t in TickMapper().q_to_ticks(Q_STAND).items() if m != WAIST_ID}


def zero_ticks_from_samples(samples):
    """calib_zero.py 用：多筆 {ID: 刻度} (機器人擺在 Isaac 0 rad 姿勢時讀到的) → (平均, 標準差)，兩個 {ID: float}。"""
    arr = np.array([[s[m] for m in LEG_MOTOR_IDS] for s in samples], np.float64)
    if arr.shape[0] == 0:
        raise ValueError("沒有任何樣本")
    mean, std = arr.mean(axis=0), arr.std(axis=0)
    return ({m: float(mean[j]) for j, m in enumerate(LEG_MOTOR_IDS)},
            {m: float(std[j]) for j, m in enumerate(LEG_MOTOR_IDS)})


# =====================================================================================
# 腳底保持水平 (部署時的後處理，不影響 policy 的觀測)
# =====================================================================================
# 腿的關節順序 (每隻腳 6 個): 0 hip_yaw, 1 hip_roll, 2 thigh(pitch), 3 calves(膝), 4 ankle(pitch), 5 ankle_roll
# 在 Isaac 的角度定義下，腳底跟機身平行的條件是 (Q_STAND 剛好滿足這兩條):
#   thigh + calves + ankle = 0          (三個 pitch 軸互相平行，加起來 = 腳底的 pitch)
#   hip_roll + ankle_roll  = 0          (兩個 roll 軸互相平行，加起來 = 腳底的 roll)
# 所以把 ankle 和 ankle_roll 改成 −(thigh + calves)、−hip_roll，腳底就一定跟機身平行。
def flatten_feet(q):
    q = np.array(q, dtype=np.float64)
    for o in (0, 6):                       # 左腳 0~5、右腳 6~11
        q[o + 4] = -(q[o + 2] + q[o + 3])
        q[o + 5] = -q[o + 1]
    return q


def foot_tilt(q):
    """回傳 [左pitch, 左roll, 右pitch, 右roll] 的腳底傾斜角 (rad)；0 = 跟機身平行。"""
    q = np.asarray(q, np.float64)
    return np.array([q[2] + q[3] + q[4], q[1] + q[5], q[8] + q[9] + q[10], q[7] + q[11]])


# =====================================================================================
# 6. IMU (yaw / pitch / roll) → 觀測的 base_ang_vel、projected_gravity
# =====================================================================================
# 實機的 IMU node (motionpackage/switch.py 的 unified_sensor_node) 發 /package/sensorpackage：
#   舊版 tku_msgs 只有 yaw / pitch / roll (度, 小數 2 位)；
#   新版 (機器人上的) 另外有 quat_*、acc_*、gyr_*、mag_*、temperature。
#   projected_gravity : 由前傾角、右傾角算
#   base_ang_vel      : gyr_unit 有給 → 直接用陀螺儀 gyr_x/y/z (建議)
#                       gyr_unit = None → 三個角度對時間差分 (舊版訊息沒有陀螺儀時的替代做法：
#                       角度只有小數 2 位、差分又慢半個取樣週期 → 很吵、有延遲)
# 陀螺儀的軸從歐拉角的對應推出來，不用另外設定：IMU 的歐拉角是 ZYX 順序
# (用機器人上的四元數驗算過：roll 繞 IMU 的 x、pitch 繞 y、yaw 繞 z) →「前傾 = +pitch」就代表
# 前傾是繞 gyr_y 正轉。所以只要確認歐拉角的對應 (IMU_CHECK)，陀螺儀就跟著對了。
#
# KID 的 base 座標: x = 右、y = 前、z = 上。所以
#   站直        → gravity = (0, 0, -1)
#   往前傾 θf   → gravity = (sin φr cos θf, sin θf, -cos φr cos θf)，y 變正
#   往右傾 φr   → x 變正
#   俯視逆時針轉 → ang_vel 的 z 為正
# 這個式子跟 Isaac 的 projected_gravity (= quat_rotate_inverse(機身姿態, (0,0,-1))) 是同一個量，
# 旋轉順序取「偏航 → 前傾 → 右傾」(= 航太的 ZYX，yaw 不影響重力方向)。
#
# IMU 的 pitch / roll / yaw 哪個是前傾、正負號為何，跟 IMU 怎麼裝有關 → 由 ImuAdapter 的參數決定，
# 要用實機確認 (kid2026_node.py 的 IMU_CHECK 模式)。
def gravity_from_tilt(fwd, right):
    """前傾角 fwd、右傾角 right (rad) → base 座標的重力單位向量。"""
    cf = math.cos(fwd)
    return np.array([math.sin(right) * cf, math.sin(fwd), -math.cos(right) * cf], np.float32)


def ang_vel_from_tilt_rates(fwd, right, d_fwd, d_right, d_left_turn):
    """角度 (rad) 和它們的變化率 (rad/s) → base 座標的機身角速度 (rad/s)。
    航太 ZYX 歐拉角變化率 → 機身角速度的公式，換成 base 座標 (x 右、y 前、z 上)。"""
    sf, cf = math.sin(fwd), math.cos(fwd)
    sr, cr = math.sin(right), math.cos(right)
    return np.array([-d_fwd * cr - d_left_turn * sr * cf,
                     d_right - d_left_turn * sf,
                     -d_fwd * sr + d_left_turn * cr * cf], np.float32)


# 歐拉角 (ZYX) 繞的是 IMU 的哪一軸 → 陀螺儀的哪個分量 (索引對應 (gyr_x, gyr_y, gyr_z))
_EULER_GYR_AXIS = {"roll": 0, "pitch": 1, "yaw": 2}
_GYR_SCALE = {"deg": math.pi / 180.0, "rad": 1.0}     # 陀螺儀單位 → rad/s

def _old_to_new_base(v):
    """舊 base（x 右、y 前、z 上）→ 新 kid.usd 的 base（x 前、y 左、z 上）。重力和角速度都用這個。"""
    return np.array([v[1], -v[0], v[2]], np.float32)

class ImuAdapter:
    """把 IMU 的 (yaw, pitch, roll) 度數 (和陀螺儀) 換成 (ang_vel, gravity)。

    forward / right / left_turn = (欄位名稱, 正負號)，例如
        forward=("pitch", -1) 代表「前傾角 = −pitch」
    gyr_unit = None  : 角速度用歐拉角差分
               "deg" : 角速度用陀螺儀，讀數單位是 度/s
               "rad" : 角速度用陀螺儀，讀數單位是 rad/s
    不管用哪一種，差分的結果都會算，存在 last_diff_ang_vel (IMU_CHECK 拿來跟陀螺儀對照)。
    """
    MIN_DT = 0.03       # 兩筆時間差小於這個就不算速度 (訊息擠在一起到達時，差分會爆大)
    MAX_DT = 0.3        # 超過這個就當作中斷過，速度歸 0、重新開始差分

    def __init__(self, forward=("pitch", 1), right=("roll", 1), left_turn=("yaw", 1), gyr_unit=None,
                 gyr_sign=(1, 1, 1)):
        # gyr_sign：陀螺儀原始讀數 (gyr_x, gyr_y, gyr_z) 各自先乘上的正負號。
        #   預設假設「gyr_x 跟 roll 的變化率同號、gyr_y 跟 pitch、gyr_z 跟 yaw」。
        #   2026-10-21 IMU_CHECK 實測三軸都反號 (60 組、相關係數 −0.91~−0.96) → 實機要設 (-1, -1, -1)。
        if len(gyr_sign) != 3 or any(s not in (1, -1) for s in gyr_sign):
            raise ValueError(f"gyr_sign 要是 3 個 ±1，收到 {gyr_sign}")
        self.gyr_sign = tuple(int(s) for s in gyr_sign)
        self.map = {"fwd": forward, "right": right, "turn": left_turn}
        for key, (field, sign) in self.map.items():
            if field not in ("yaw", "pitch", "roll") or sign not in (1, -1):
                raise ValueError(f"IMU 對應 {key}={(field, sign)}：欄位要是 yaw/pitch/roll，正負號要是 ±1")
        if len({field for field, _ in self.map.values()}) != 3:
            raise ValueError(f"IMU 對應重複用到同一個欄位: {self.map}")
        if gyr_unit is not None and gyr_unit not in _GYR_SCALE:
            raise ValueError(f"gyr_unit 要是 None / 'deg' / 'rad'，收到 {gyr_unit!r}")
        self.gyr_scale = None if gyr_unit is None else _GYR_SCALE[gyr_unit]
        self.reset()

    def reset(self):
        self.ref = None                                  # 差分的基準 (t, 前傾, 右傾, 左轉) rad
        self.rate = np.zeros(3, np.float64)              # (d前傾, d右傾, d左轉) rad/s
        self.last_diff_ang_vel = np.zeros(3, np.float32)  # 差分算出來的角速度 (對照用)

    def gyro_to_base(self, gyr):
        """陀螺儀 (gyr_x, gyr_y, gyr_z) → base 座標的角速度 (rad/s)。

        base 的角速度分量 (跟 Isaac 的 base_ang_vel 一樣)：
            [0] 繞右軸，+ = 往後仰 (抬頭)   = −前傾的轉速
            [1] 繞前軸，+ = 往右倒          = +右傾的轉速
            [2] 繞上軸，+ = 俯視逆時針 (左轉)
        """
        g = [float(x) * self.gyr_scale * s for x, s in zip(gyr, self.gyr_sign)]
        (f_field, f_sign), (r_field, r_sign), (t_field, t_sign) = (
            self.map["fwd"], self.map["right"], self.map["turn"])
        return _old_to_new_base(np.array([-f_sign * g[_EULER_GYR_AXIS[f_field]],
                                        r_sign * g[_EULER_GYR_AXIS[r_field]],
                                        t_sign * g[_EULER_GYR_AXIS[t_field]]], np.float32))

    def angles(self, yaw, pitch, roll):
        """IMU 讀數 (度) → (前傾, 右傾, 左轉) rad"""
        v = {"yaw": yaw, "pitch": pitch, "roll": roll}
        return tuple(math.radians(sign * float(v[field])) for field, sign in
                     (self.map["fwd"], self.map["right"], self.map["turn"]))
    
    def update(self, t, yaw, pitch, roll, gyr=None):
        """收到一筆 IMU (t = 收到的時間 s；gyr = 陀螺儀原始讀數 (gyr_x, gyr_y, gyr_z))。
        回傳 (ang_vel, gravity, (前傾, 右傾) rad)。"""
        if not all(math.isfinite(float(x)) for x in (yaw, pitch, roll)):
            raise ValueError(f"IMU 讀數不是有限值: yaw={yaw} pitch={pitch} roll={roll}")
        if self.gyr_scale is not None:
            if gyr is None or len(gyr) != 3:
                raise ValueError(f"gyr_unit 有設定，要給 3 個陀螺儀讀數，收到 {gyr}")
            if not all(math.isfinite(float(x)) for x in gyr):
                raise ValueError(f"陀螺儀讀數不是有限值: {gyr}")
        fwd, right, turn = self.angles(yaw, pitch, roll)
        if self.ref is None or t - self.ref[0] > self.MAX_DT:
            self.ref = (t, fwd, right, turn)
            self.rate[:] = 0.0
        elif t - self.ref[0] >= self.MIN_DT:
            dt = t - self.ref[0]
            d_turn = (turn - self.ref[3] + math.pi) % (2 * math.pi) - math.pi     # yaw 跨過 ±180° 也對
            self.rate[:] = ((fwd - self.ref[1]) / dt, (right - self.ref[2]) / dt, d_turn / dt)
            self.ref = (t, fwd, right, turn)
        self.last_diff_ang_vel = _old_to_new_base(ang_vel_from_tilt_rates(fwd, right, *self.rate))
        ang_vel = self.last_diff_ang_vel if self.gyr_scale is None else self.gyro_to_base(gyr)
        return ang_vel, _old_to_new_base(gravity_from_tilt(fwd, right)), (fwd, right)
    
# =====================================================================================
# 把 2~4 串起來：一次 step = 組觀測 → 跑 policy → 算目標角
# =====================================================================================
class Kid2026Controller:
    def __init__(self, model_path):
        self.policy = Policy(model_path)
        self.hist = ObsHistory()
        self.reset()

    def reset(self):
        """對應 Isaac 的 env reset：步數歸零、上一步 action 歸零、觀測歷史清空。"""
        self.k = 0
        self.last_action = np.zeros(12, np.float32)
        self.hist.reset()

    def step(self, cmd, ang_vel, gravity, q, dq, march=False):
        """cmd = [vx, vy, wz]；ang_vel、gravity = 機身座標 3 維；q、dq = 12 關節 (LEG_JOINT_NAMES 順序)。
        march = True：原地踏步 (見 gait_clock)。回傳 (目標角 q_target[12], info dict)。"""
        p, standing = gait_clock(self.k, cmd, march)
        two_pi = np.float32(2.0 * math.pi)
        terms = {
            "base_ang_vel": ang_vel,
            "projected_gravity": gravity,
            "velocity_commands": cmd,
            "joint_pos": np.asarray(q, np.float32) - Q_STAND,       # joint_pos_rel
            "joint_vel": dq,                                        # joint_vel_rel (預設速度 = 0)
            "actions": self.last_action,                            # last_action
            "gait_phase": [np.sin(two_pi * p), np.cos(two_pi * p)],
            "standing_mode": [1.0 if standing else 0.0],
        }
        obs = self.hist.push(terms)
        action = self.policy(obs)
        q_target = Q_STAND + np.float32(ACTION_SCALE) * action    # JointPositionAction (clip: null)
        info = dict(k=self.k, phase=float(p), standing=standing, swing=swing_leg(float(p)),
                    action=action, obs=obs)
        self.last_action = action
        self.k += 1
        return q_target.astype(np.float32), info
