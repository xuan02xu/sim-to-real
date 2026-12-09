#!/usr/bin/env python3
"""
kid_policy_node.py — ROS2 外殼: 50 Hz 跑 policy，發布 sensor_msgs/JointState 刻度

對應 policy: kid2026 / 2026-12-09_14-07-52 (240 維觀測 = 48 × 5 步歷史)

流程:
  1. (有設 IMU) 等 IMU 資料
  2. 等 /joint_states 最多 JS_WAIT_S 秒，拿到目前刻度
  3. RAMP_S 秒: 從目前刻度線性移到站姿刻度 (由 Q_STAND 算出)
       收不到 /joint_states → REQUIRE_JOINT_STATES=True 時停止；False 時直接送站姿 (會跳)
  4. HOLD_S 秒: 停在站姿
  5. policy: 每 20 ms → q_target → 夾限 → 刻度 → JointState
     傾斜超過 FALL_TILT_DEG 或輸出 NaN → 停止發布 (馬達停在最後一個指令)

刻度錨點: ZERO_TICKS (kid_policy_core.py，目前全部 2048) = 腿全直 = Isaac 0 rad
  站姿刻度 = ZERO_TICKS + DIR × SIGN × TPR × Q_STAND (站高 21 cm)，不再用 Parameter.py 的 STAND_GP
  「2048 = 全直」已在實機量測確認 (2026-12-09)；換馬達或重裝後要再量，偏差超過 ±1° (訓練範圍)
    policy 的每個觀測和目標都會偏同樣的量。

執行: python3 kid_policy_node.py   (設定都在下面，不吃命令列參數)
"""
import glob
import importlib
import importlib.util
import os
import select
import sys
import termios
import threading
import time
import tty

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState

from kid_policy_core import (KidPolicy, TickMapper, ImuAdapter, LEG_MOTOR_IDS, WAIST_ID, POLICY_DT, ZERO_TICKS, is_standing,
                             IK_SIGN, Q_MIN, Q_MAX, Q_STAND, GAIT_PERIOD, GAIT_STEPS, STANCE_RATIO)

# =====================================================================================
# 設定
# =====================================================================================
HERE = os.path.dirname(os.path.abspath(__file__))
ONNX_PATH = os.path.join(HERE, "policy.onnx")
PARAM_PY = ""                       # 空字串 = 自動在 ~/ros2_kid 找 Parameter.py
OUT_TOPIC = "/joint_commands"

CMD = (0.0, 0.0, 0.0)               # [vx 前+, vy 左+, wz 左轉+]；訓練範圍 vx -0.3~0.5, vy ±0.2, wz ±1.0
                                    # |v| < 0.064 且 |wz| < 0.1 → 站立模式 (相位凍結)
MARCH = False                       # True + CMD 全 0 = 原地踏步 (訓練有 march 模式)

# 鍵盤 (在執行這支程式的終端機按，不用按 Enter)；CMD / MARCH 是開始時的初始值
KEYBOARD = True
KEY_STEP_VX = 0.1                   # w / s 每按一次
KEY_STEP_VY = 0.1                   # a / d
KEY_STEP_WZ = 0.25                  # q / e
CMD_MIN = (-0.3, -0.2, -1.0)        # 訓練的指令範圍 (env.yaml commands.base_velocity.ranges)
CMD_MAX = (0.5, 0.2, 1.0)
KEY_HELP = (
    "鍵盤: w/s 前進/後退 ±{:.2f}  a/d 左/右平移 ±{:.2f}  q/e 左轉/右轉 ±{:.2f}\n"
    "      空白鍵 = 指令歸零 (站立)  m = 原地踏步 開/關  x = 緊急停止 (停止發布)  Ctrl-C = 結束\n"
    "      注意: |v| < 0.064 且 |wz| < 0.1 會被當成站立 (相位凍結)"
).format(KEY_STEP_VX, KEY_STEP_VY, KEY_STEP_WZ)

FEEDBACK = "model"                  # 觀測裡的關節角 / 速度從哪來:
                                    #   "joint_states" = 馬達回讀 (實機建議用這個)
                                    #   "model"        = 用馬達模型估計: 晚 MODEL_DELAY_STEPS 步、每步追上 MODEL_ALPHA
                                    #   "command"      = 上一步指令 (= 瞬間到位)。★ 會讓 policy 25 Hz 來回抖，只留著對照
MODEL_DELAY_STEPS = 1               # 訓練的馬達延遲 20~40 ms (DelayedDCMotor 8~16 × 2.5 ms)
MODEL_ALPHA = 0.4                   # PD 72.861 / 2.747 → 時間常數約 38 ms → 每 20 ms 追上約 41%
REQUIRE_JOINT_STATES = True         # True: 收不到 /joint_states 就不啟動 (無法做緩升)
JS_WAIT_S = 2.0
RAMP_S = 2.0                        # 從目前姿勢移到站姿的時間
HOLD_S = 1.0                        # 站姿停留時間，之後才開始 policy

MAX_STEP_RAD = 0.0                  # 每步目標角最多變化 (rad)；0 = 不限制
                                    # 離線測: 走路時每步目標變化 p50 ≈ 0.26 rad，設 0.15 會 98% 的步數都被夾 → 預設關
FALL_TILT_DEG = 40.0                # 傾斜超過就停止 (訓練的終止條件是 0.8 rad ≈ 46°)；需要 IMU

# IMU (自訂 msg: quat_w/x/y/z, acc_x/y/z [g], gyr_x/y/z [deg/s])
IMU_TOPIC = ""                      # 空字串 = 不用 IMU (角速度 0、重力站直，假值)
IMU_MSG = ""                        # 例如 "tku_msgs/msg/Imu"
IMU_AXES = ""                       # 感測器 x,y,z 各指向 base 哪個方向 (base: 前 +X、左 +Y、上 +Z)
GRAVITY_SOURCE = "quat"             # "quat" 或 "acc"
IMU_CHECK = False                   # True = 只印 IMU 換算結果，不發任何馬達指令

STATUS_EVERY = 5                    # 畫面刷新: 每幾步更新一次 (5 步 = 0.1 s)
LOG_FILE = os.path.join(HERE, "kid_policy_node.log")   # 終端機模式下，所有訊息寫到這裡 (畫面只留狀態)
LOG_EVERY = 25                      # 輸出不是終端機時 (例如導到檔案)，改成每幾步印一行 log
# =====================================================================================

ALL_IDS = [WAIST_ID] + LEG_MOTOR_IDS


def find_parameter_py():
    root = os.path.expanduser("~/ros2_kid")
    hits = [p for p in glob.glob(os.path.join(root, "**", "Parameter.py"), recursive=True)
            if not any(seg in p.split(os.sep) for seg in ("build", "install", "log"))]
    if len(hits) != 1:
        raise RuntimeError(f"在 {root} 找到 {len(hits)} 個 Parameter.py: {hits}\n請在程式開頭設定 PARAM_PY")
    return hits[0]


def load_parameter_py(path):
    spec = importlib.util.spec_from_file_location("kid_parameter", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    dir_map = {int(k): int(v) for k, v in mod.DIR.items()}
    stand_gp = {int(k): int(v) for k, v in getattr(mod, "STAND_GP", {}).items()}
    return dir_map, stand_gp


def import_msg_type(type_str):
    parts = type_str.split("/")
    if len(parts) != 3 or parts[1] != "msg":
        raise ValueError(f"IMU_MSG 格式要像 \"套件/msg/型別\"，拿到 {type_str!r}")
    return getattr(importlib.import_module(f"{parts[0]}.msg"), parts[2])


class ScreenLog:
    """終端機模式: 訊息寫到 LOG_FILE，畫面不印 (error 另外記下來顯示在狀態區)。
    非終端機: 照常交給 ROS logger。"""

    def __init__(self, ros_logger, tty, path):
        self.lg, self.tty = ros_logger, tty
        self.f = open(path, "w", buffering=1, encoding="utf-8") if tty else None
        self.alert = ""            # 顯示在狀態區最後一行的錯誤
        self._last = {}            # throttle 用

    def _w(self, level, msg, throttle_duration_sec=None):
        if not self.tty:
            fn = getattr(self.lg, level)
            return fn(msg, throttle_duration_sec=throttle_duration_sec) if throttle_duration_sec else fn(msg)
        if throttle_duration_sec:
            key, now = msg[:12], time.monotonic()
            if now - self._last.get(key, -1e9) < throttle_duration_sec:
                return
            self._last[key] = now
        self.f.write(f"{time.strftime('%H:%M:%S')} [{level.upper()}] {msg}\n")
        if level == "error":
            self.alert = msg

    def info(self, msg, **kw):
        self._w("info", msg, **kw)

    def warn(self, msg, **kw):
        self._w("warn", msg, **kw)

    def error(self, msg, **kw):
        self._w("error", msg, **kw)


class KidPolicyNode(Node):
    def __init__(self):
        super().__init__("kid_policy_node")
        self.tty_status = sys.stdout.isatty()
        self.log = ScreenLog(self.get_logger(), self.tty_status, LOG_FILE)
        if self.tty_status:
            print(f"訊息寫到 {LOG_FILE}", flush=True)
        log = self.log
        self.policy = KidPolicy(ONNX_PATH)
        param_py = PARAM_PY or find_parameter_py()
        self.dir_map, self.stand_gp = load_parameter_py(param_py)
        missing = [m for m in ALL_IDS if m not in self.stand_gp] + [m for m in LEG_MOTOR_IDS if m not in self.dir_map]
        if missing:
            raise RuntimeError(f"Parameter.py 的 DIR / STAND_GP 缺少 ID {missing}")
        self.mapper = TickMapper(ZERO_TICKS, self.dir_map, np.zeros(12), IK_SIGN)
        self.stand_ticks = self.mapper.q_to_ticks(Q_STAND)
        self.stand_ticks[WAIST_ID] = self.stand_gp[WAIST_ID]       # 腰不歸 policy 管，沿用 STAND_GP
        diff = {m: self.stand_ticks[m] - self.stand_gp[m] for m in LEG_MOTOR_IDS}
        log.info(f"Parameter.py = {param_py}\n  DIR = { {m: self.dir_map[m] for m in LEG_MOTOR_IDS} }\n"
                 f"  零點刻度 ZERO_TICKS = {ZERO_TICKS}\n"
                 f"  站姿刻度 (由 Q_STAND 算) = {self.stand_ticks}\n"
                 f"  跟 STAND_GP 的差 (刻度) = {diff}")

        self.lock = threading.Lock()
        self.latest_ticks = {}
        self.create_subscription(JointState, "/joint_states", self._js_cb, qos_profile_sensor_data)

        self.imu, self.imu_raw = None, None
        if IMU_TOPIC:
            if not IMU_MSG or not IMU_AXES:
                raise RuntimeError("用 IMU 時 IMU_MSG 和 IMU_AXES 都要設")
            self.imu = ImuAdapter(IMU_AXES)
            self.create_subscription(import_msg_type(IMU_MSG), IMU_TOPIC, self._imu_cb, qos_profile_sensor_data)
            log.info(f"IMU: {IMU_TOPIC} ({IMU_MSG}) axes={IMU_AXES} 重力來源={GRAVITY_SOURCE}\nR=\n{self.imu.R}")
        else:
            log.warn("沒有設 IMU_TOPIC → 角速度=0、重力=站直 (假值)；跌倒偵測關閉")
        if IMU_CHECK and self.imu is None:
            raise RuntimeError("IMU_CHECK=True 需要先設 IMU_TOPIC")

        self.pub = self.create_publisher(JointState, OUT_TOPIC, 10)
        self.cmd = np.array(CMD, np.float64)
        self.march = bool(MARCH)
        self.estop = False
        step_s = GAIT_PERIOD / 2
        log.info(f"步態 (訓練時固定，跟速度無關): 週期 {GAIT_PERIOD:.2f} s = {1 / GAIT_PERIOD:.2f} Hz "
                 f"({GAIT_STEPS} 個 policy step)，一步 {step_s:.2f} s = 每秒 {1 / step_s:.2f} 步，"
                 f"每隻腳支撐 {GAIT_PERIOD * STANCE_RATIO:.2f} s / 擺動 {GAIT_PERIOD * (1 - STANCE_RATIO):.2f} s")
        log.info(f"CMD={CMD} MARCH={MARCH} FEEDBACK={FEEDBACK} 發布到 {OUT_TOPIC}"
                 + (" (IMU_CHECK: 不發布)" if IMU_CHECK else ""))

        self.state = "wait"            # wait → ramp → hold → run → stopped
        self.t_state = time.monotonic()
        self.ramp_from = None
        self.q_sent = Q_STAND.astype(np.float32).copy()
        self.q_prev = None
        self.n_clip = 0
        self.t_cycle = None            # 上一次相位回到 0 的時間 (實測步頻用)
        self.T_meas = None             # 最近一次實測的週期
        self.events = []               # 鍵盤 thread 產生的訊息，交給 timer thread 印
        self._render_n = 0             # 畫面刷新計數
        self._screen_init = False
        self.view = dict(k=0, phase=None, standing=True, amax=None, gravity=None, ticks=None)
        self.imu_lines = None          # IMU_CHECK 模式的畫面
        self.timer = self.create_timer(POLICY_DT, self._step)

        self._tty_old = None
        if KEYBOARD:
            if sys.stdin.isatty():
                self._tty_old = termios.tcgetattr(sys.stdin)
                tty.setcbreak(sys.stdin.fileno())        # 單鍵輸入、不回顯；輸出和 Ctrl-C 照常
                threading.Thread(target=self._key_loop, daemon=True).start()
                log.info(KEY_HELP)
            else:
                log.warn("stdin 不是終端機 → 鍵盤控制關閉 (用 CMD / MARCH 的固定值)")

    # ---------------- 鍵盤 ----------------
    def restore_terminal(self):
        if self.tty_status and self._screen_init:
            sys.stdout.write("\033[?25h\n")      # 恢復游標
            sys.stdout.flush()
        if self._tty_old is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._tty_old)
            self._tty_old = None

    def _key_loop(self):
        while rclpy.ok() and self._tty_old is not None:
            r, _, _ = select.select([sys.stdin], [], [], 0.1)
            if r:
                self._on_key(sys.stdin.read(1))

    def _on_key(self, ch):
        ch = ch.lower()
        steps = {"w": (0, KEY_STEP_VX), "s": (0, -KEY_STEP_VX), "a": (1, KEY_STEP_VY), "d": (1, -KEY_STEP_VY),
                 "q": (2, KEY_STEP_WZ), "e": (2, -KEY_STEP_WZ)}
        with self.lock:
            if ch in steps:
                i, dv = steps[ch]
                self.cmd[i] = float(np.clip(round(self.cmd[i] + dv, 4), CMD_MIN[i], CMD_MAX[i]))
            elif ch == " ":
                self.cmd[:] = 0.0
                self.march = False
            elif ch == "m":
                self.march = not self.march
            elif ch == "x":
                self.estop = True
            else:
                return
            cmd, march = self.cmd.copy(), self.march
            if ch == "x":
                self.events.append(("error", "按下 x：緊急停止"))
            else:
                self.events.append(("info", f"指令 vx={cmd[0]:+.2f} vy={cmd[1]:+.2f} wz={cmd[2]:+.2f} "
                                    f"原地踏步={'開' if march else '關'}"
                                    + ("  (站立模式)" if is_standing(cmd, march) else "")))

    # ---------------- callbacks ----------------
    def _js_cb(self, msg):
        with self.lock:
            for name, pos in zip(msg.name, msg.position):
                try:
                    self.latest_ticks[int(name)] = int(pos)
                except ValueError:
                    pass

    def _imu_cb(self, msg):
        with self.lock:
            self.imu_raw = (np.array([msg.quat_w, msg.quat_x, msg.quat_y, msg.quat_z]),
                            np.array([msg.acc_x, msg.acc_y, msg.acc_z]),
                            np.array([msg.gyr_x, msg.gyr_y, msg.gyr_z]))

    def _imu_values(self):
        with self.lock:
            raw = self.imu_raw
        if raw is None:
            return None
        quat, acc, gyr = raw
        return self.imu.ang_vel(gyr), self.imu.gravity_from_quat(quat), self.imu.gravity_from_acc(acc)

    # ---------------- helpers ----------------
    def _publish(self, ticks):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = [str(m) for m in ALL_IDS]
        msg.position = [float(ticks[m]) for m in ALL_IDS]
        self.pub.publish(msg)

    def _stop(self, why):
        self.state = "stopped"
        self.log.error(f"停止發布: {why}  (馬達停在最後一個指令；Ctrl-C 結束)")

    # ---------------- 畫面 (整個終端機只顯示狀態，原地刷新) ----------------
    def _flush_events(self):
        with self.lock:
            ev, self.events = self.events, []
        for level, msg in ev:
            getattr(self.log, level)(msg)

    def _status_lines(self, now):
        with self.lock:
            cmd, march = self.cmd.copy(), self.march
        v = self.view
        tag = {"wait": "等待 /joint_states", "hold": "站姿", "run": "policy", "stopped": "停止"}.get(self.state, self.state)
        if self.state == "ramp":
            tag = f"移到站姿 {min((now - self.t_state) / RAMP_S, 1.0) * 100 if RAMP_S > 0 else 100:3.0f}%"
        mode = "站立" if v["standing"] else ("原地踏步" if march else "走路")
        T = self.T_meas
        freq = (f"實測 {T:.3f} s ({1 / T:.2f} Hz)" if T else "實測 --") + f" / 設計 {GAIT_PERIOD:.3f} s ({1 / GAIT_PERIOD:.2f} Hz)"
        phase = f"{v['phase']:.3f}" if v["phase"] is not None else "--"
        amax = f"{v['amax']:.2f}" if v["amax"] is not None else "--"
        grav = np.round(v["gravity"], 2) if v["gravity"] is not None else "--"
        ticks = [v["ticks"][m] for m in LEG_MOTOR_IDS] if v["ticks"] else "--"
        t = now - self.t_state if self.t_state is not None else 0.0
        lines = [
            f"[{tag}] 第{v['k']:6d}步 {t:7.1f}s  指令 vx {cmd[0]:+.2f} vy {cmd[1]:+.2f} wz {cmd[2]:+.2f}  {mode}",
            f"  相位 {phase}  步頻 {freq}",
            f"  |a|max {amax}  被夾 {self.n_clip}  重力 {grav}  FEEDBACK={FEEDBACK}",
            f"  刻度 ID10-21 {ticks}",
        ]
        if self.log.alert:
            lines.append(f"  ★ {self.log.alert}")
        return lines

    def _render(self, now):
        self._render_n += 1
        if not self.tty_status or (self._render_n - 1) % STATUS_EVERY:
            return
        lines = self.imu_lines if self.imu_lines else self._status_lines(now)
        out = "" if self._screen_init else "\033[?25l\033[2J"      # 第一次: 藏游標、清畫面
        self._screen_init = True
        out += "\033[H" + "".join(ln + "\033[K\n" for ln in lines) + "\033[J"
        sys.stdout.write(out)
        sys.stdout.flush()

    def _gravity_and_angvel(self):
        if self.imu is None:
            return np.zeros(3, np.float32), np.array([0, 0, -1], np.float32)
        w, gq, ga = self._imu_values()
        return w, (ga if GRAVITY_SOURCE == "acc" else gq)

    # ---------------- main loop ----------------
    def _step(self):
        now = time.monotonic()
        self._flush_events()
        try:
            self._step_inner(now)
        finally:
            self._render(now)

    def _step_inner(self, now):
        log = self.log
        if self.state == "stopped":
            return
        if self.estop:
            return self._stop("緊急停止 (x)")

        if IMU_CHECK:
            v = self._imu_values()
            if v is None:
                log.info("等待 IMU...", throttle_duration_sec=1.0)
            else:
                w, gq, ga = v
                log.info(f"角速度(base, rad/s)={np.round(w, 3)}  重力(四元數)={np.round(gq, 3)}  "
                         f"重力(加速度計)={np.round(ga, 3)}", throttle_duration_sec=0.5)
                self.imu_lines = ["[IMU_CHECK] 不發布馬達指令",
                                  f"  角速度(base, rad/s) {np.round(w, 3)}",
                                  f"  重力(四元數)        {np.round(gq, 3)}",
                                  f"  重力(加速度計)      {np.round(ga, 3)}"]
            return

        if self.imu is not None and self._imu_values() is None:
            log.info("等待 IMU 資料...", throttle_duration_sec=1.0)
            self.t_state = now
            return

        if self.state == "wait":
            with self.lock:
                ok = all(m in self.latest_ticks for m in ALL_IDS)
                cur = {m: self.latest_ticks[m] for m in ALL_IDS} if ok else None
            if ok:
                self.ramp_from = cur
                log.info(f"目前刻度 = {cur}\n{RAMP_S:.1f} s 內移到站姿")
            elif now - self.t_state < JS_WAIT_S:
                log.info("等待 /joint_states (ID 9~21)...", throttle_duration_sec=1.0)
                return
            elif REQUIRE_JOINT_STATES:
                return self._stop(f"{JS_WAIT_S} s 內沒收到完整的 /joint_states (ID 9~21)，無法緩升到站姿")
            else:
                self.ramp_from = dict(self.stand_ticks)
                log.warn("收不到 /joint_states → 直接送站姿，馬達會直接跳過去")
            self.state, self.t_state = "ramp", now
            return

        if self.state == "ramp":
            s = min((now - self.t_state) / RAMP_S, 1.0) if RAMP_S > 0 else 1.0
            ticks = {}
            for m in ALL_IDS:
                d = (self.stand_ticks[m] - self.ramp_from[m] + 2048) % 4096 - 2048   # 走最短的方向
                ticks[m] = int(round(self.ramp_from[m] + s * d)) % 4096
            self._publish(ticks)
            self.view["ticks"] = ticks
            if s >= 1.0:
                self.state, self.t_state = "hold", now
                log.info(f"到站姿，停 {HOLD_S:.1f} s 後開始 policy")
            return

        if self.state == "hold":
            self._publish(self.stand_ticks)
            self.view["ticks"] = self.stand_ticks
            if now - self.t_state >= HOLD_S:
                self.state, self.t_state = "run", now
                self.policy.reset()
                self.q_sent = self.mapper.ticks_to_q(self.stand_ticks)
                self.q_model = self.q_sent.copy()
                self.sent_hist = [self.q_sent.copy()] * (MODEL_DELAY_STEPS + 1)
                self.q_prev = None
                self.t_cycle = None
                self.T_meas = None
                log.info("開始 policy")
            return

        # ---------------- run ----------------
        ang_vel, gravity = self._gravity_and_angvel()
        if self.imu is not None:
            tilt = np.degrees(np.arccos(np.clip(-gravity[2] / max(np.linalg.norm(gravity), 1e-6), -1, 1)))
            if tilt > FALL_TILT_DEG:
                return self._stop(f"傾斜 {tilt:.1f}° > {FALL_TILT_DEG}°")

        if FEEDBACK == "joint_states":
            with self.lock:
                if not all(m in self.latest_ticks for m in LEG_MOTOR_IDS):
                    return self._stop("FEEDBACK=joint_states 但 /joint_states 缺資料")
                q_leg = self.mapper.ticks_to_q(self.latest_ticks)
        else:
            q_leg = self.q_model.copy() if FEEDBACK == "model" else self.q_sent.copy()
        dq_leg = np.zeros(12, np.float32) if self.q_prev is None else (q_leg - self.q_prev) / POLICY_DT
        self.q_prev = q_leg.copy()

        with self.lock:
            cmd, march = self.cmd.copy(), self.march
        q_target, info = self.policy.step(cmd, ang_vel, gravity, q_leg, dq_leg, march=march)
        if not np.all(np.isfinite(q_target)):
            return self._stop(f"policy 輸出非有限值: {info['action']}")

        q = np.clip(q_target, Q_MIN, Q_MAX)
        if MAX_STEP_RAD > 0:
            q = np.clip(q, self.q_sent - MAX_STEP_RAD, self.q_sent + MAX_STEP_RAD)
        n_hit = int(np.sum(np.abs(q - q_target) > 1e-6))
        self.n_clip += n_hit

        ticks = self.mapper.q_to_ticks(q)
        ticks[WAIST_ID] = self.stand_ticks[WAIST_ID]
        self.q_sent = self.mapper.ticks_to_q(ticks)     # 馬達實際收到的角度 (含取整)
        self.sent_hist = self.sent_hist[1:] + [self.q_sent.copy()]
        self.q_model = self.q_model + MODEL_ALPHA * (self.sent_hist[0] - self.q_model)   # 下一步的關節角估計
        self._publish(ticks)

        k = info["k"]
        # 實測步頻: 走路時每次相位回到 0 (每 GAIT_STEPS 步) 用真實時間量一次週期
        if info["standing"]:
            self.t_cycle = None
        elif k % GAIT_STEPS == 0:
            if self.t_cycle is not None:
                self.T_meas = now - self.t_cycle
            self.t_cycle = now
        if info["standing"]:
            self.T_meas = None
        self.view = dict(k=k, phase=info["phase"], standing=info["standing"],
                         amax=float(np.abs(info["action"]).max()), gravity=gravity, ticks=ticks)
        if not self.tty_status and LOG_EVERY > 0 and k % LOG_EVERY == 0:
            log.info(" | ".join(ln.strip() for ln in self._status_lines(now)))


def main():
    rclpy.init()
    node = KidPolicyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.restore_terminal()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
