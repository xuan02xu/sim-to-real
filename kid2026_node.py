# -*- coding: utf-8 -*-
"""
kid2026_node.py — 把 KID2026 policy 的輸出換成馬達刻度，每 20 ms 發到 /joint_commands

執行:  python3 kid2026_node.py          (設定都寫在下面「設定」區，不用帶參數)
停止:  Ctrl+C                            (停止後馬達會停在最後一筆指令的位置)

同一個資料夾要有: kid2026_core.py、policy.onnx (= kid2026/2026-12-09_14-07-52/exported/policy.onnx)
執行前: 先關掉 walking_strategy / motion_strategy，它們也會發 /joint_commands

流程 (每 20 ms 一次):
  階段 1 HOLD  : 送理想站姿 STAND_TICKS (= 模擬的預設站姿 Q_STAND)，給馬達時間走到站姿
  階段 2 POLICY: 組觀測 → 跑 policy → 目標角 → 安全限制 → 腳底水平修正 → 刻度 → 發布

鍵盤操作 (CONTROL = "keyboard"，預設)：在執行這支程式的終端機按
  W/S 前進/後退、A/D 左/右平移、Q/E 順/逆時鐘轉，按住才動、放開 = 站立、空白鍵 = 立刻站立
  HOLD 和 policy 開頭先站 (POLICY_STAND_S) 的時候按鍵不作用。速度在設定區的 KEY_CMDS 改

觀測裡跟感測器有關的部分：
  base_ang_vel / projected_gravity:
    IMU_MODE = "on"  : 訂閱 /package/sensorpackage，在 kid2026_core 的 ImuAdapter 換成重力方向和角速度：
                       重力 ← pitch/roll (度)；角速度 ← 陀螺儀 gyr_x/y/z (IMU_ANG_VEL = "gyr")
                       或角度差分 (IMU_ANG_VEL = "diff"，舊版訊息沒有陀螺儀時用)。
                       IMU 斷線 (超過 IMU_TIMEOUT_S 沒新資料)、開始時沒站直、跑到一半傾斜太大
                       → policy 暫停、慢慢回到站姿；IMU 恢復後 policy 從頭開始。
    IMU_MODE = "off" : 假設值 ang_vel = 0、gravity = (0, 0, -1)
    ★ IMU 的哪個角是前傾、正負號還沒在實機確認過 → 先用 IMU_CHECK = True 確認 (見設定區)
  joint_pos / joint_vel (JOINT_OBS_MODE)：
      "nominal"  (預設) : 開迴路，永遠填「在預設站姿、速度 0」
      "loopback"        : 開迴路，填上一步送出的目標角 (假設馬達每步都準確到位)、速度 = 目標角差 / 0.02 s
                          → 測試結果會正回饋震盪 (大腿 73~88% 的步數來回翻轉)，只留著做比較
      "feedback"        : 閉迴路，訂閱 driver_node.py 的 /joint_states (Present Position 刻度)，
                          用 TickMapper.ticks_to_q 換回 Isaac 關節角；速度 = 位置差分或 /joint_velocities。
                          回讀斷線 (超過 JOINT_TIMEOUT_S)、開始時沒在站姿附近、跑到一半跟指令差太多
                          → policy 暫停、慢慢回到站姿；恢復後 policy 從頭開始。
  ★ 用 "feedback" 之前先確認換算方向：FEEDBACK_CHECK = True 跑起來 (不會發馬達指令)，
     關掉扭力 (/set_torque) 後用手把機器人「蹲低」(兩腳一起彎膝)：
       Isaac 角度的 knee 要變正、hip pitch 和 ankle pitch 要變負，而且左右腳正負號一樣
       (左右馬達裝的方向相反，刻度會一增一減，但換算後的 Isaac 角度要同號)
     方向反了 → kid2026_core.py 的 DIR / SIGN 有錯，閉迴路會變成正回饋，不能跑。

IMU 的訊息型別 tku_msgs 編在 ROS2_WS (~/ros2_kid)。IMU_ANG_VEL = "gyr" 時要用「新版」的 SensorPackage.msg
(有 gyr_x/y/z，跟機器人上的一樣)，舊版會在啟動時直接報錯。這支程式放哪個資料夾都可以：
找不到 tku_msgs 時會自動 source ROS2_WS/install/setup.bash 再重新啟動自己一次，不用手動 source。
"""
import atexit
import csv
import os
import re
import select
import shutil
import sys
import termios
import time
import tty
import unicodedata

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from kid2026_core import (ALL_IDS, CMD_RANGE, LEG_JOINT_NAMES, LEG_MOTOR_IDS, OBS_DIM, POLICY_DT,  # noqa: E402
                          Q_STAND, STAND_TICKS, ImuAdapter, Kid2026Controller, TickMapper, flatten_feet,
                          STAND_ANG_THRESH, STAND_VEL_THRESH, foot_tilt)

# =====================================================================================
# 設定
# =====================================================================================
MODEL_PATH = os.path.join(HERE, "policy.onnx")   # 也可以直接指向 model_100.pt (需要裝 torch)
TOPIC = "/joint_commands"

# 速度指令從哪裡來
#   "keyboard" : 在執行這支程式的終端機用鍵盤操作 (見下面 KEY_CMDS)。按住才動，沒按 = 站立
#   "fixed"    : 固定用下面的 CMD_VX / CMD_VY / CMD_WZ / CMD_MARCH
CONTROL = "keyboard"
# 鍵盤：按住某個鍵時送的速度指令 (vx 前為正, vy 左為正, wz 俯視逆時針為正)。一次只能一個鍵
#   (終端機只會連發「最後按下」的那個鍵，兩個鍵同時按住只會認後按的那個)。空白鍵 = 立刻站立
KEY_CMDS = {
    "w": (0.1, 0.0, 0.0),       # 前進
    "s": (-0.1, 0.0, 0.0),      # 後退
    "a": (0.0, 0.1, 0.0),      # 左平移 (新 kid.usd 的 +y 是左邊)
    "d": (0.0, -0.1, 0.0),       # 右平移
    "q": (0.0, 0.0, -0.5),      # 順時鐘轉 (俯視)
    "e": (0.0, 0.0, 0.5),       # 逆時鐘轉 (俯視)
}
# 終端機收不到「放開」，只收得到按下和按住時的自動連發 → 一段時間沒再收到就當作放開。
#   按下後要等系統的連發延遲 (通常 0.25~0.6 s) 才開始連發，所以第一次等久一點；開始連發後放開 0.2 s 內就站。
#   如果按住時會「走一下停一下」，就把 KEY_FIRST_HOLD_S 調大 (你的連發延遲比較長)
KEY_FIRST_HOLD_S = 0.7
KEY_REPEAT_HOLD_S = 0.2

# CONTROL = "fixed" 時的速度指令。KID 的「前進」是 +vx；|(vx,vy)| < 0.064 且 |wz| < 0.1 時是站立模式 (相位凍結、原地站)
CMD_VX = 0.0        # 前進 m/s    訓練範圍 -0.3 ~ 0.5   (0.0 = 原地站著)
CMD_VY = 0.0        # 側移 m/s    訓練範圍 -0.2 ~ 0.2   (+ = 左)
CMD_WZ = 0.0        # 轉向 rad/s  訓練範圍 -1.0 ~ 1.0

# 原地踏步 (2026-10-22)：True 而且上面三個指令都在死區內 → policy 兩腳輪流踏步、停在原地 (相位照跑、standing_mode = 0)。
#   需要 2026-10-22 以後、有 march 模式訓練出來的 policy。有移動指令時這個旗標沒有作用 (本來就是走路)。
#   CONTROL = "keyboard" 時不作用 (沒按鍵 = 站立)
CMD_MARCH = True

HOLD_S = 2.0        # 階段 1：先停在理想站姿幾秒
# 階段 2 開頭先讓 policy「站」幾秒 (指令 0、站立模式)，再換成上面的 CMD_* / CMD_MARCH。
#   = 訓練時每個 episode 開頭先站 1~2 秒 (motion_command.start_stand_range_s)：policy 只練過「站好 → 起步」，
#     沒練過一開始就走。0 = 不先站 (2026-10-20 以前訓練的 policy 用 0 也可以)。
POLICY_STAND_S = 1.5
RUN_S = 0.0         # 階段 2：policy 跑幾秒後自動停止 (0 = 不限，Ctrl+C 才停)

# 安全限制 (0 = 關閉)。沒有回讀時 policy 的輸出可能越推越大，這兩個會把目標角夾住
MAX_STEP_RAD = 1  # 每 20 ms 每個關節最多動 0.1 rad (≈ 65 刻度，= 5 rad/s)
MAX_DEV_RAD = 0.6   # 每個關節最多偏離 Q_STAND 0.6 rad (≈ 391 刻度)

# 腳底保持水平：True = 腳踝 pitch / roll 不用 policy 的輸出，改成由髖和膝算出來，讓腳底跟機身平行
#   (policy 在站姿會對腳踝下 2~8° 的指令；模擬裡 PD 很軟 (kp=25) 不會真的轉到，實機馬達會照做 → 腳踝歪)
FLAT_FEET = False

# 觀測的 joint_pos / joint_vel 從哪裡來 (見檔頭說明)
#   "nominal"  : 開迴路，永遠填「在預設站姿、速度 0」
#   "loopback" : 開迴路，填上一步送出的目標角 (會正回饋震盪，只留著比較)
#   "feedback" : 閉迴路，訂閱 driver 的 /joint_states (馬達實際位置)
#                第一次用之前先跑 FEEDBACK_CHECK = True 確認換算方向 (方向錯 = 正回饋，很危險)
JOINT_OBS_MODE = "nominal"
JOINT_STATES_TOPIC = "/joint_states"        # driver_node.py 發的實際位置 (刻度)，每 20 ms 一筆
JOINT_VEL_TOPIC = "/joint_velocities"       # driver_node.py 發的實際速度 (要開 read_velocity:=true，否則全是 0)
# joint_vel 從哪裡來："diff" = 兩筆 /joint_states 的位置差分 (1 刻度 / 20 ms ≈ 0.077 rad/s)
#                    "motor" = /joint_velocities (Dynamixel 單位 0.229 rpm)
JOINT_VEL_SOURCE = "diff"
JOINT_TIMEOUT_S = 0.1           # 超過這麼久沒新的 /joint_states → policy 暫停回站姿 (driver 每 20 ms 一筆)
JOINT_START_DEV_RAD = 0.15      # policy 開始 (或暫停後重新開始) 時，每個關節實際角度要在 Q_STAND ± 這個範圍內 (≈ 98 刻度)
JOINT_TRACK_ERR_RAD = 0.5       # policy 跑的時候，實際角度跟上一步指令差超過這個 → 當作卡住 / 撞到，暫停 (0 = 不檢查)
FEEDBACK_CHECK = False          # True = 只印回讀換算結果，不發任何馬達指令 (確認換算方向用，見檔頭說明)

# IMU (觀測的 base_ang_vel、projected_gravity)
IMU_MODE = "off"                 # "on" = 用 IMU；"off" = 假設值 (不晃、站直)
IMU_TOPIC = "/package/sensorpackage"   # unified_sensor_node 發的 tku_msgs/SensorPackage
IMU_TIMEOUT_S = 0.15            # 超過這麼久沒新資料 → policy 暫停回站姿 (IMU 每 50 ms 一筆，0.15 s = 連掉 2 筆)
IMU_START_TILT_DEG = 10.0       # policy 開始 (或暫停後重新開始) 時，前傾 / 右傾要在這個角度內
IMU_FALL_TILT_DEG = 40.0        # policy 跑的時候傾斜超過這個 → 當作跌倒，暫停回站姿
# IMU 的哪個角度是「前傾 / 右傾 / 左轉 (俯視逆時針)」，(欄位, 正負號)  ★ 還沒在實機確認
#   確認方法: IMU_CHECK = True 跑起來 (不會發馬達指令)，用手把機器人
#     往前傾 → 印出的「前傾」要變正、重力 y 變正
#     往右傾 → 「右傾」要變正、重力 x 變正
#     俯視逆時針轉 → 角速度 z 要為正
#   方向反了就把正負號改成 -1；前傾跑到「右傾」那欄，就把 "pitch" / "roll" 對調
#   陀螺儀的軸跟著這三行自動推 (roll ↔ gyr_x、pitch ↔ gyr_y、yaw ↔ gyr_z)，不用另外設定
IMU_FORWARD = ("pitch", -1)     # 2026-10-21 實測：往前傾 pitch 為正
IMU_RIGHT = ("roll", +1)        # 2026-10-21 實測：往左傾 roll 為正 → 右傾 = −roll
IMU_LEFT_TURN = ("yaw", +1)     # 2026-10-21 實測：俯視逆時針 yaw 為正
# 角速度 (觀測的 base_ang_vel) 從哪裡來
#   "gyr"  : 陀螺儀 gyr_x/y/z (建議；需要新版 tku_msgs)
#   "diff" : yaw/pitch/roll 對時間差分 (舊版訊息沒有陀螺儀時才用；角度只有小數 2 位 → 很吵、有延遲)
IMU_ANG_VEL = "gyr"
# 陀螺儀讀數的單位："deg" = 度/s、"rad" = rad/s。★ 還沒確認：靜止時讀數 ±0.06~0.12，看起來是 度/s。
#   確認方法：IMU_CHECK 模式下用手前傾 / 側倒 / 轉機器人，看印出來的「陀螺儀」和「差分」兩組角速度
#   大小是否接近 (單位錯了會差 57 倍)、正負號是否一致 (不一致 = 歐拉角跟陀螺儀的軸對應不是上面的假設)
IMU_GYR_UNIT = "deg"
# 陀螺儀 (gyr_x, gyr_y, gyr_z) 各自的正負號。2026-10-21 IMU_CHECK 實測：三軸都跟歐拉角的變化率反號
#   (「陀螺儀換算」和「差分」60 組全部反號、大小比 ≈ 1) → (-1, -1, -1)。
#   確認方法：IMU_CHECK 動機器人時，「陀螺儀換算」和「差分」每一軸都要同號、大小接近。
IMU_GYR_SIGN = (+1, +1, -1)
IMU_CHECK = False               # True = 只印 IMU 換算結果，不發任何馬達指令 (確認上面的對應用)
ROS2_WS = os.path.expanduser("~/ros2_kid")     # tku_msgs (IMU 的訊息型別) 編在這個 ROS2 工作區
# IMU 的 node 是相對模式：收到 /sensorset reset 時會把「當下」當成 0°。歸零時機器人要站直，否則重力方向整個偏掉

LOG_EVERY = 25      # 每幾步印一行 (25 步 = 0.5 s)
# 每一筆送出的刻度都存到 logs/kid2026_日期_時間.csv (跟這支程式同資料夾)。看波形: python3 plot_ticks.py --last
LOG_CSV = False

# 動作來源：
#   "policy" : 實機跑 policy (開迴路，見檔頭)
#   "replay" : 不跑 policy，直接重播「模擬裡機器人實際做出的關節角度」(REPLAY_CSV 的 act_ID 欄)
#              → 實機做的就是模擬做的動作。用來分辨撞腳的原因：
#                 replay 也撞 → 馬達方向 (DIR × SIGN) 或站姿錨點有問題
#                 replay 不撞 → 問題在 policy 開迴路 / 實機比模擬硬 (模擬 hip roll 只跟到指令的 27%)
#              REPLAY_CSV 由 IsaacLab/scripts/kid/record_sim_ticks.py 產生 (PLAY_SPEED 要跟 CMD_VY 一樣)
#              安全限制 MAX_STEP_RAD / MAX_DEV_RAD 照樣作用；FLAT_FEET 不作用 (模擬的腳踝角度原樣送出)
SOURCE = "policy"
REPLAY_CSV = "/home/xu/IsaacLab/logs/rsl_rl/kid2026/2026-10-07_20-31-28/exported/sim_ticks_v0.1.csv"
REPLAY_SKIP_S = 1.0     # 跳過模擬開頭幾秒 (從站姿起步的過渡)，之後整數個步態週期循環重播


IMU_CSV_COLS = (["imu_age_ms", "imu_fwd_deg", "imu_right_deg", "grav_x", "grav_y", "grav_z",
                 "angvel_x", "angvel_y", "angvel_z", "raw_yaw", "raw_pitch", "raw_roll",
                 "raw_gyr_x", "raw_gyr_y", "raw_gyr_z"])


def imu_csv_values(imu_latest, gyr_raw, now):
    """CSV 一列的 IMU 欄位 (順序 = IMU_CSV_COLS)。還沒有 IMU 資料 / IMU_MODE = off → 全部空字串。"""
    if imu_latest is None:
        return [""] * len(IMU_CSV_COLS)
    t, ang_vel, gravity, tilt, ypr = imu_latest
    out = [f"{(now - t) * 1000:.1f}", f"{np.degrees(tilt[0]):.3f}", f"{np.degrees(tilt[1]):.3f}"]
    out += [f"{float(v):.5f}" for v in gravity] + [f"{float(v):.5f}" for v in ang_vel]
    out += [f"{float(v):.3f}" for v in ypr]
    out += [f"{float(v):.3f}" for v in gyr_raw] if gyr_raw is not None else ["", "", ""]
    return out


class KeyboardCmd:
    """鍵盤字元 → 目前按住哪個鍵 → 速度指令。不碰終端機，可以單獨測試。

    終端機沒有「放開」事件：按住時是「按下 → 等連發延遲 → 每 ~33 ms 再送一次」。
    所以最後一次收到之後超過 hold 秒就當作放開；還沒開始連發時用比較長的 first_hold。
    """
    ESC_SEQ = re.compile(r"\x1b(\[[0-9;]*[A-Za-z~]|O.)?")     # 方向鍵等跳脫序列 (例如 ↑ = ESC [ A，不能當成 'a')

    def __init__(self, key_cmds, first_hold_s, repeat_hold_s):
        self.key_cmds = {k.lower(): np.asarray(v, np.float32) for k, v in key_cmds.items()}
        self.first_hold, self.repeat_hold = float(first_hold_s), float(repeat_hold_s)
        self.key = None                   # 目前按住的鍵 (None = 沒按)
        self.t_key = 0.0                  # 最後一次收到這個鍵的時間
        self.repeating = False            # 這個鍵已經收到第二次 (= 開始自動連發)

    def update(self, text, now):
        """text = 這段時間收到的字元。回傳目前按住的鍵 (None = 沒按)。"""
        for ch in self.ESC_SEQ.sub("", text).lower():
            if ch in self.key_cmds:
                self.repeating = ch == self.key
                self.key, self.t_key = ch, now
            elif ch == " ":
                self.key = None
        if self.key is not None:
            hold = self.repeat_hold if self.repeating else self.first_hold
            if now - self.t_key > hold:
                self.key = None
        return self.key

    def cmd(self):
        return self.key_cmds[self.key].copy() if self.key else np.zeros(3, np.float32)


class TerminalKeys:
    """把終端機切成 cbreak：按鍵立刻讀得到、不顯示在畫面上。Ctrl+C 照樣能停。結束時一定要 restore()。"""

    def __init__(self):
        if not sys.stdin.isatty():
            raise RuntimeError("CONTROL = 'keyboard' 要在終端機裡直接執行 (現在 stdin 不是終端機，"
                               "例如用 launch 檔或背景執行)。不能的話把 CONTROL 改成 'fixed'")
        self.fd = sys.stdin.fileno()
        self.old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        atexit.register(self.restore)     # 程式當掉也還原，不然終端機打字會看不到

    def read(self):
        data = b""
        while select.select([self.fd], [], [], 0)[0]:
            chunk = os.read(self.fd, 1024)
            if not chunk:
                break
            data += chunk
        return data.decode(errors="ignore")

    def restore(self):
        if self.old is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)
            self.old = None


class StatusPanel:
    """終端機最上面固定幾行，原地刷新狀態 ([POLICY] / [REPLAY] / [FEEDBACK_CHECK] / [IMU_CHECK])。

    用 ANSI 捲動區 (DECSTBM)：第 n+1 ~ H 行是捲動區，一般 log (警告、按鍵、暫停…) 照樣在那裡往上捲；
    最上面 n 行留給狀態，每次覆寫。stdout 不是終端機 (例如導到檔案) 時 enabled = False，呼叫端改用 logger 印。
    """

    def __init__(self, stream=sys.stdout):
        self.out = stream
        self.enabled = self.usable(stream)
        self.n = 0            # 目前保留給狀態的行數
        self.size = None      # 上次的終端機大小 (寬, 高)
        if self.enabled:
            atexit.register(self.close)

    @staticmethod
    def usable(stream=sys.stdout):
        """stdout 是真的終端機才能原地刷新 (導到檔案、TERM=dumb 時不行)。"""
        return stream.isatty() and os.environ.get("TERM", "") not in ("", "dumb")

    @staticmethod
    def _wrap(text, width):
        """依顯示寬度折行 (中文字佔 2 格)，回傳每一行。自己折行才算得出實際佔幾行。"""
        rows = []
        for line in text.split("\n"):
            cur, w = "", 0
            for ch in line:
                cw = 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
                if w + cw > width:
                    rows.append(cur)
                    cur, w = "", 0
                cur += ch
                w += cw
            rows.append(cur)
        return rows

    def show(self, text):
        cols, lines = shutil.get_terminal_size()
        rows = self._wrap(text, max(cols - 1, 10))[:max(lines - 3, 1)]   # 至少留 3 行給一般 log
        n = len(rows)
        buf = ""
        if n != self.n or (cols, lines) != self.size:
            buf += self._reserve(n, lines)
        self.size = (cols, lines)
        buf += "\0337"                                   # 存游標 (在捲動區裡)
        for i, r in enumerate(rows):
            buf += f"\033[{1 + i};1H\033[2K{r}"
        buf += "\0338"                                   # 游標回捲動區
        self.out.write(buf)
        self.out.flush()

    def _reserve(self, n, lines):
        """保留最上面 n 行，第 n+1 ~ H 行是捲動區。
        變多 k 行 → 捲動區內容先往上捲 k 行、游標跟著上移，再把游標夾在新捲動區的第一行以下
                    (最舊的幾行 log 會被狀態蓋掉，最新的 log 和游標位置保留)；
        變少 → 清掉讓出來的行，游標不動。"""
        old = self.n if self.size is not None and self.size[1] == lines else 0
        buf = ""
        if old == 0:
            buf += "\0337\033[r\0338"                    # 第一次 / 換了視窗高度：先確定是整個畫面捲動，游標不動
        if n > old:
            k = n - old
            buf += f"\033[{k}S\033[{k}A"                 # 捲動區往上捲 k 行 (游標不動)，游標再上移 k 行 (到頂會停)
            buf += "\0337"
            buf += f"\033[{n + 1};{lines}r"              # 新捲動區 (這個指令會把游標移到左上角)
            # 回到剛才的位置；若落在狀態區 (第 1~n 行)，先下 k 再上 k → 夾在捲動區第一行 (第 n+1 行)
            buf += f"\0338\033[{k}B\033[{k}A"
        else:
            buf += "\0337"
            buf += "".join(f"\033[{r};1H\033[2K" for r in range(n + 1, old + 1))
            buf += f"\033[{n + 1};{lines}r\0338"
        self.n = n
        return buf

    def close(self):
        """還原捲動區，游標移到最底下，之後的輸出從最下面接著印 (狀態留在最上面)。"""
        if self.enabled and self.n:
            lines = shutil.get_terminal_size()[1]
            self.out.write(f"\033[r\033[{lines};1H\n")
            self.out.flush()
            self.n = 0


def key_label(key):
    names = {"w": "前進", "s": "後退", "a": "左平移", "d": "右平移", "q": "順時鐘轉", "e": "逆時鐘轉"}
    return f"{key.upper()} {names.get(key, '')}".strip()


class Kid2026Node(Node):
    def __init__(self):
        super().__init__("kid2026_policy")
        self.panel = StatusPanel()        # [POLICY] / [REPLAY] / CHECK 狀態在終端機最上面原地刷新
        if IMU_MODE not in ("on", "off"):
            raise ValueError(f"IMU_MODE 要是 'on' 或 'off'，現在是 {IMU_MODE!r}")
        if IMU_CHECK and IMU_MODE != "on":
            raise ValueError("IMU_CHECK = True 時 IMU_MODE 要是 'on'")
        if IMU_ANG_VEL not in ("gyr", "diff"):
            raise ValueError(f"IMU_ANG_VEL 要是 'gyr' 或 'diff'，現在是 {IMU_ANG_VEL!r}")
        self.imu = None                   # ImuAdapter；IMU_MODE = "off" 時是 None
        self.imu_latest = None            # (收到的時間, ang_vel, gravity, (前傾, 右傾) rad, (yaw, pitch, roll) 度)
        self.imu_count = 0
        self.imu_gyr_raw = None           # 最新一筆陀螺儀原始讀數 (gyr_x, gyr_y, gyr_z)，IMU_CHECK 印出來用
        self.paused = False               # IMU 或關節回讀有問題 → policy 暫停中
        if JOINT_OBS_MODE not in ("nominal", "loopback", "feedback"):
            raise ValueError(f"JOINT_OBS_MODE 要是 'nominal' / 'loopback' / 'feedback'，現在是 {JOINT_OBS_MODE!r}")
        if JOINT_VEL_SOURCE not in ("diff", "motor"):
            raise ValueError(f"JOINT_VEL_SOURCE 要是 'diff' 或 'motor'，現在是 {JOINT_VEL_SOURCE!r}")
        if IMU_CHECK and FEEDBACK_CHECK:
            raise ValueError("IMU_CHECK 和 FEEDBACK_CHECK 一次只開一個")
        self.mapper = TickMapper()
        self.joint_latest = None          # (收到的時間, 刻度 {ID: int}, q (12,), dq (12,))
        self.joint_count = 0
        self.joint_prev = None            # 上一筆 (stamp 秒, q)，位置差分用
        self.joint_vel_latest = None      # (收到的時間, dq (12,))，JOINT_VEL_SOURCE = "motor" 用
        self.joint_bad = 0                # 不完整 / 不合理而略過的 /joint_states 筆數
        if IMU_MODE == "on":
            self._setup_imu()
        if JOINT_OBS_MODE == "feedback" or FEEDBACK_CHECK:
            self._setup_joint_feedback()
        if IMU_CHECK:
            self.get_logger().warning("IMU_CHECK 模式：只印 IMU，不發任何馬達指令。"
                                      "前傾 / 右傾 / 左轉 機器人，確認正負號 (見設定區說明)")
            self.timer = self.create_timer(0.5, self._print_imu)
            return
        if FEEDBACK_CHECK:
            self.get_logger().warning("FEEDBACK_CHECK 模式：只印關節回讀，不發任何馬達指令。"
                                      "關掉扭力後用手蹲低機器人，確認換算方向 (見檔頭說明)")
            self.timer = self.create_timer(0.5, self._print_joints)
            return

        self.ctrl = Kid2026Controller(MODEL_PATH)
        self.pub = self.create_publisher(JointState, TOPIC, 10)
        if CONTROL not in ("keyboard", "fixed"):
            raise ValueError(f"CONTROL 要是 'keyboard' 或 'fixed'，現在是 {CONTROL!r}")
        self.keyboard = KeyboardCmd(KEY_CMDS, KEY_FIRST_HOLD_S, KEY_REPEAT_HOLD_S) \
            if CONTROL == "keyboard" and SOURCE == "policy" else None
        self.term = None                  # TerminalKeys，__init__ 最後才開 (中途報錯時終端機不會被改掉)
        self.key = None                   # 目前按住的鍵 (log 用)
        self.cmd = np.zeros(3, np.float32) if self.keyboard else np.array([CMD_VX, CMD_VY, CMD_WZ], np.float32)
        self.march = CMD_MARCH and self.keyboard is None
        self.cmd_used = np.zeros(3, np.float32)    # 這一步實際給 policy 的指令 (HOLD / 暫停 / 先站時是 0)，記在 CSV

        self.hold_steps = int(round(HOLD_S / POLICY_DT))
        self.policy_stand_steps = int(round(POLICY_STAND_S / POLICY_DT))
        self.cmd_zero = np.zeros(3, np.float32)
        self.run_steps = int(round(RUN_S / POLICY_DT)) if RUN_S > 0 else 0
        self.n = 0                        # 總共發了幾筆 (含 HOLD)
        self.q_sent = None                # 上一步送出的 12 個關節角 (由刻度反算)
        self.q_sent_prev = None           # 上上步
        self.n_clipped = 0                # 被安全限制夾住的次數 (關節 × 步)
        self.t0 = None
        self.t_last = None
        self.dts = []
        self.infer_ms = []
        self.done = False
        if SOURCE not in ("policy", "replay"):
            raise ValueError(f"SOURCE 要是 'policy' 或 'replay'，現在是 {SOURCE!r}")
        self.replay = self._load_replay() if SOURCE == "replay" else None
        self.k_replay = 0
        self.csv_f = self.csv_w = None
        if LOG_CSV:
            os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
            path = os.path.join(HERE, "logs", time.strftime("kid2026_%Y%m%d_%H%M%S.csv"))
            self.csv_f = open(path, "w", newline="")
            self.csv_w = csv.writer(self.csv_f)
            # meas_* = 同一時刻 /joint_states 的實際刻度 (沒接回讀時留空)
            # imu_* = 這一步送出時最新的 IMU (= policy 這一步看到的；IMU_MODE = off 時留空)：
            #   imu_age_ms        : 這筆 IMU 是多久以前收到的
            #   imu_fwd/right_deg : 換算後的前傾 / 右傾角
            #   grav_* / angvel_* : 換算到機身座標、餵給 policy 的 projected_gravity / base_ang_vel (rad/s)
            #   raw_*             : IMU 原始讀數 (yaw/pitch/roll 度、gyr 原始單位)，事後要重新換算時用
            #   cmd_*             : 這一步給 policy 的速度指令 (鍵盤操作時看得出什麼時候按了什麼)
            self.csv_w.writerow(["t", "stage"] + [f"tick_{m}" for m in ALL_IDS]
                                + [f"meas_{m}" for m in LEG_MOTOR_IDS] + IMU_CSV_COLS + ["cmd_vx", "cmd_vy", "cmd_wz"])
            self.get_logger().info(f"送出的刻度記錄到 {path}  (看波形: python3 plot_ticks.py --last)")

        self._print_startup()
        if self.keyboard is not None:
            self.term = TerminalKeys()
        self.timer = self.create_timer(POLICY_DT, self._on_timer)

    # ---------------------------------------------------------------------------------
    def _print_startup(self):
        log = self.get_logger().info
        log(f"模型 = {MODEL_PATH} ({self.ctrl.policy.kind}, 觀測 {OBS_DIM} 維 → action 12 維)")
        log(f"發布到 {TOPIC}，每 {POLICY_DT * 1000:.0f} ms 一筆，ID {ALL_IDS[0]}~{ALL_IDS[-1]}")
        dead = lambda c: np.linalg.norm(c[:2]) < STAND_VEL_THRESH and abs(float(c[2])) < STAND_ANG_THRESH  # noqa: E731
        if self.keyboard is not None:
            cmds = self.keyboard.key_cmds
            log("速度指令 = 鍵盤 (在這個終端機按，按住才動、放開 = 站立、空白鍵 = 立刻站立、Ctrl+C = 結束)")
            for k, c in cmds.items():
                log(f"   {key_label(k):10s} vx={c[0]:+.2f} vy={c[1]:+.2f} wz={c[2]:+.2f}")
                if dead(c):
                    self.get_logger().warning(f"{k.upper()} 的指令在站立死區內 (|(vx,vy)| < {STAND_VEL_THRESH} 且 "
                                              f"|wz| < {STAND_ANG_THRESH})，按了也只會站著")
            if CMD_MARCH:
                self.get_logger().warning("CMD_MARCH 在鍵盤模式不作用 (沒按鍵 = 站立)")
        else:
            cmds = {"fixed": self.cmd}
            log(f"速度指令 vx={CMD_VX} vy={CMD_VY} wz={CMD_WZ}  (前進 = +vx)")
            if CMD_MARCH and not dead(self.cmd):
                self.get_logger().warning("CMD_MARCH = True 但速度指令不在站立死區內 → 一般走路，踏步旗標沒有作用")
            log(f"原地踏步 CMD_MARCH = {CMD_MARCH}" + ("（指令 0 → 踏步）" if CMD_MARCH and dead(self.cmd) else ""))
        for name, c in cmds.items():
            for key, v in zip(("vx", "vy", "wz"), c):
                lo, hi = CMD_RANGE[key]
                if not lo <= v <= hi:
                    self.get_logger().warning(f"{name}: {key}={v} 超出訓練範圍 [{lo}, {hi}]，policy 沒看過這個指令")
        log(f"流程: HOLD {HOLD_S:.1f}s → POLICY 先站 {POLICY_STAND_S:.1f}s（指令 0）→ POLICY "
            f"{'不限時間' if self.run_steps == 0 else f'{RUN_S:.1f}s'}")
        log(f"安全限制: 每步 {MAX_STEP_RAD} rad, 偏離站姿 {MAX_DEV_RAD} rad (0 = 關閉)")
        log(f"動作來源 SOURCE = {SOURCE}" + (f" ({REPLAY_CSV})" if SOURCE == "replay" else ""))
        log(f"腳底保持水平 FLAT_FEET = {FLAT_FEET}" + (" (replay 模式不作用)" if SOURCE == "replay" else ""))
        t_stand = self.mapper.q_to_ticks(Q_STAND)
        log("關節對應  (增益 = DIR × SIGN；刻度 = 零點 ZERO_TICKS + 增益 × 651.9 × q；站姿 = q 取 Q_STAND)")
        for j, m in enumerate(LEG_MOTOR_IDS):
            log(f"   ID{m:2d} {LEG_JOINT_NAMES[j]:20s} 增益 {self.mapper.gain[j]:+.0f}  "
                f"零點 {self.mapper.base[j]:7.1f}  站姿 {t_stand[m]:4d}  (Q_STAND {np.degrees(Q_STAND[j]):+6.1f}°)")
        if self.imu is None:
            self.get_logger().warning("IMU_MODE = off：角速度 = 0、重力 = (0, 0, -1) 是假設值")
        if JOINT_OBS_MODE != "feedback":
            self.get_logger().warning(f"沒有用馬達回讀，觀測裡的關節角 / 速度是假設值 "
                                      f"(JOINT_OBS_MODE = {JOINT_OBS_MODE}，見檔頭說明)")

    # ---------------------------------------------------------------------------------
    def _setup_imu(self):
        try:
            from tku_msgs.msg import SensorPackage
        except ImportError as e:
            raise RuntimeError(f"import tku_msgs 失敗：確認 {ROS2_WS}/install 裡有 tku_msgs (要先 colcon build)，"
                               f"或改設定區的 ROS2_WS (或把 IMU_MODE 設成 'off')") from e
        has_gyr = all(hasattr(SensorPackage(), f) for f in ("gyr_x", "gyr_y", "gyr_z"))
        if IMU_ANG_VEL == "gyr" and not has_gyr:
            raise RuntimeError(f"這台電腦的 tku_msgs/SensorPackage 沒有 gyr_x/y/z (舊版)：把機器人上的 "
                               f"SensorPackage.msg 複製到 {ROS2_WS}/src/tku_msgs/msg/ 再 colcon build，"
                               f"或暫時把 IMU_ANG_VEL 改成 'diff'。"
                               f"(兩邊的訊息定義不一樣時，就算 diff 模式也可能收不到 / 收到錯的資料)")
        self.imu = ImuAdapter(IMU_FORWARD, IMU_RIGHT, IMU_LEFT_TURN,
                              gyr_unit=IMU_GYR_UNIT if IMU_ANG_VEL == "gyr" else None, gyr_sign=IMU_GYR_SIGN)
        self.has_gyr = has_gyr
        self.create_subscription(SensorPackage, IMU_TOPIC, self._imu_cb, 10)
        ang = f"陀螺儀 ({IMU_GYR_UNIT}/s)" if IMU_ANG_VEL == "gyr" else "角度差分"
        self.get_logger().info(
            f"IMU: 訂閱 {IMU_TOPIC}  前傾={IMU_FORWARD} 右傾={IMU_RIGHT} 左轉={IMU_LEFT_TURN}  角速度 = {ang}  "
            f"超時 {IMU_TIMEOUT_S}s、開始時傾斜 < {IMU_START_TILT_DEG}°、跌倒 > {IMU_FALL_TILT_DEG}°")

    def _imu_cb(self, msg):
        now = time.monotonic()
        gyr = (msg.gyr_x, msg.gyr_y, msg.gyr_z) if self.has_gyr else None
        try:
            ang_vel, gravity, tilt = self.imu.update(now, msg.yaw, msg.pitch, msg.roll, gyr)
        except ValueError as e:
            self.get_logger().warning(f"[IMU] 忽略這筆: {e}", throttle_duration_sec=1.0)
            return
        self.imu_latest = (now, ang_vel, gravity, tilt, (msg.yaw, msg.pitch, msg.roll))
        self.imu_gyr_raw = gyr
        self.imu_count += 1

    def _imu_problem(self, starting):
        """IMU 能不能拿來跑 policy。可以 → None；不行 → 原因 (字串)。
        starting = policy 準備從第 0 步開始 (用比較嚴的傾斜限制)。"""
        if self.imu_latest is None:
            return "一筆 IMU 都沒收到 (unified_sensor_node 有開嗎？IMU 有接上嗎？)"
        age = time.monotonic() - self.imu_latest[0]
        if age > IMU_TIMEOUT_S:
            return f"IMU 最新一筆是 {age:.2f}s 前 (超過 {IMU_TIMEOUT_S}s，共收到 {self.imu_count} 筆)"
        fwd, right = np.degrees(self.imu_latest[3])
        limit = IMU_START_TILT_DEG if starting else IMU_FALL_TILT_DEG
        if max(abs(fwd), abs(right)) > limit:
            what = "開始時沒站直" if starting else "傾斜太大 (跌倒？)"
            return f"{what}：前傾 {fwd:+.1f}° 右傾 {right:+.1f}° (限制 {limit}°)"
        return None

    def _imu_text(self):
        """log 用的一小段 IMU 狀態"""
        _, w, g, tilt, _ = self.imu_latest
        fwd, right = np.degrees(tilt)
        r2 = lambda v: [round(float(x), 2) for x in v]           # float32 直接印會變 0.009999999776
        return f"前傾{fwd:+5.1f}° 右傾{right:+5.1f}° 重力={r2(g)} 角速度={r2(w)}"

    def _status(self, text):
        """週期性的狀態：終端機 → 最上面原地刷新；不是終端機 → 照舊用 logger 一筆一筆印。"""
        if self.panel.enabled:
            self.panel.show(text)
        else:
            self.get_logger().info(text)

    def _print_imu(self):
        """IMU_CHECK 模式：每 0.5 s 印一次"""
        if self.imu_latest is None:
            self._status(f"[IMU_CHECK] 還沒收到 {IMU_TOPIC}")
            return
        age = time.monotonic() - self.imu_latest[0]
        y, p, r = self.imu_latest[4]
        text = (f"[IMU_CHECK] 共 {self.imu_count} 筆 (最新 {age:.2f}s 前) | "
                f"yaw={y:+7.2f} pitch={p:+7.2f} roll={r:+7.2f} → {self._imu_text()}")
        if self.imu_gyr_raw is not None:
            # 陀螺儀換算的角速度 vs 角度差分的角速度：動作時兩組應該大小接近、正負號相同
            r2 = lambda v: [round(float(x), 2) for x in v]       # noqa: E731
            gx, gy, gz = self.imu_gyr_raw
            text += (f"\n            陀螺儀原始 gyr=({gx:+.2f}, {gy:+.2f}, {gz:+.2f}) | "
                     f"角速度 rad/s：陀螺儀換算={r2(self.imu.gyro_to_base(self.imu_gyr_raw)) if self.imu.gyr_scale else '未使用'}"
                     f"  差分={r2(self.imu.last_diff_ang_vel)}")
        self._status(text)

    # ---------------------------------------------------------------------------------
    def _setup_joint_feedback(self):
        self.create_subscription(JointState, JOINT_STATES_TOPIC, self._joint_cb, 10)
        if JOINT_VEL_SOURCE == "motor":
            self.create_subscription(JointState, JOINT_VEL_TOPIC, self._joint_vel_cb, 10)
        vel = (f"{JOINT_VEL_TOPIC} (driver 要開 read_velocity:=true)" if JOINT_VEL_SOURCE == "motor"
               else "位置差分")
        self.get_logger().info(
            f"關節回讀: 訂閱 {JOINT_STATES_TOPIC}  速度 = {vel}  超時 {JOINT_TIMEOUT_S}s、"
            f"開始時偏離站姿 < {JOINT_START_DEV_RAD} rad、跟指令差 > {JOINT_TRACK_ERR_RAD} rad 就暫停")

    def _parse_ids(self, msg, values):
        """JointState 的 name ('10', '11', ...) + values → {ID: float}，只留腿的 12 顆。"""
        out = {}
        for name, v in zip(msg.name, values):
            try:
                m = int(name)
            except ValueError:
                continue
            if m in LEG_MOTOR_IDS:
                out[m] = float(v)
        return out

    def _joint_cb(self, msg):
        now = time.monotonic()
        ticks = self._parse_ids(msg, msg.position)
        missing = [m for m in LEG_MOTOR_IDS if m not in ticks]
        # driver 還沒讀到的馬達填 0.0；刻度合理範圍 1~4095
        bad = [m for m in LEG_MOTOR_IDS if m in ticks and not (np.isfinite(ticks[m]) and 0 < ticks[m] < 4096)]
        if missing or bad:
            self.joint_bad += 1
            self.get_logger().warning(f"[回讀] 略過這筆：缺 ID {missing}、不合理 {[(m, ticks[m]) for m in bad]}",
                                      throttle_duration_sec=1.0)
            return
        ticks = {m: int(round(ticks[m])) for m in LEG_MOTOR_IDS}
        q = self.mapper.ticks_to_q(ticks)
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if stamp <= 0:
            stamp = now
        dq = np.zeros(12, np.float32)
        if self.joint_prev is not None:
            dt = stamp - self.joint_prev[0]
            if 0.005 <= dt <= 0.1:
                dq = ((q - self.joint_prev[1]) / dt).astype(np.float32)
            elif self.joint_latest is not None and 0 < dt < 0.005:
                dq = self.joint_latest[3]                 # 兩筆擠在一起到達 → 沿用上一個速度
        self.joint_prev = (stamp, q)
        self.joint_latest = (now, ticks, q, dq)
        self.joint_count += 1

    def _joint_vel_cb(self, msg):
        """/joint_velocities：Dynamixel 速度單位 0.229 rpm → Isaac 關節角速度 rad/s (方向 = DIR × SIGN)。"""
        v = self._parse_ids(msg, msg.velocity)
        if not all(m in v for m in LEG_MOTOR_IDS):
            return
        raw = np.array([v[m] for m in LEG_MOTOR_IDS], np.float64)
        dq = raw * (0.229 * 2.0 * np.pi / 60.0) * self.mapper.gain
        self.joint_vel_latest = (time.monotonic(), dq.astype(np.float32))

    def _joint_problem(self, starting):
        """關節回讀能不能拿來跑 policy。可以 → None；不行 → 原因 (字串)。"""
        if self.joint_latest is None:
            return f"一筆 {JOINT_STATES_TOPIC} 都沒收到 (driver_node 有開嗎？ROS_DOMAIN_ID 一樣嗎？)"
        age = time.monotonic() - self.joint_latest[0]
        if age > JOINT_TIMEOUT_S:
            return f"關節回讀最新一筆是 {age:.2f}s 前 (超過 {JOINT_TIMEOUT_S}s，共收到 {self.joint_count} 筆)"
        if JOINT_VEL_SOURCE == "motor":
            if self.joint_vel_latest is None or time.monotonic() - self.joint_vel_latest[0] > JOINT_TIMEOUT_S:
                return f"{JOINT_VEL_TOPIC} 沒有新資料 (driver 要開 read_velocity:=true)"
        q = self.joint_latest[2]
        if starting:
            dev = np.abs(q - Q_STAND)
            j = int(dev.argmax())
            if dev[j] > JOINT_START_DEV_RAD:
                return (f"開始時沒在站姿附近：{LEG_JOINT_NAMES[j]} 偏離 {np.degrees(dev[j]):.1f}° "
                        f"(限制 {np.degrees(JOINT_START_DEV_RAD):.1f}°)")
        elif JOINT_TRACK_ERR_RAD > 0 and self.q_sent is not None:
            err = np.abs(q - self.q_sent)
            j = int(err.argmax())
            if err[j] > JOINT_TRACK_ERR_RAD:
                return (f"{LEG_JOINT_NAMES[j]} 實際跟指令差 {np.degrees(err[j]):.1f}° "
                        f"(限制 {np.degrees(JOINT_TRACK_ERR_RAD):.1f}°，卡住或撞到？)")
        return None

    def _print_joints(self):
        """FEEDBACK_CHECK 模式：每 0.5 s 印一次每顆馬達的回讀和換算後的 Isaac 角度"""
        if self.joint_latest is None:
            self._status(f"[FEEDBACK_CHECK] 還沒收到 {JOINT_STATES_TOPIC} (略過 {self.joint_bad} 筆不完整的)")
            return
        t, ticks, q, dq = self.joint_latest
        if JOINT_VEL_SOURCE == "motor" and self.joint_vel_latest is not None:
            dq = self.joint_vel_latest[1]
        lines = [f"[FEEDBACK_CHECK] 共 {self.joint_count} 筆 (最新 {time.monotonic() - t:.2f}s 前)   "
                 f"Isaac 角度 = 相對 Q_STAND；蹲低時 knee 要變正、hip pitch / ankle pitch 要變負，左右同號"]
        names = ["hip yaw", "hip roll", "hip pitch", "knee", "ankle pitch", "ankle roll"]
        for j6, name in enumerate(names):
            row = []
            for side, o in (("L", 0), ("R", 6)):
                j, m = o + j6, LEG_MOTOR_IDS[o + j6]
                row.append(f"{side} ID{m:2d} 刻度{ticks[m]:5d} (站姿{STAND_TICKS[m]:5d}, {ticks[m] - STAND_TICKS[m]:+5d}) "
                           f"→ {np.degrees(q[j] - Q_STAND[j]):+6.1f}° {np.degrees(dq[j]):+7.1f}°/s")
            lines.append(f"   {name:11s} " + "   |   ".join(row))
        self._status("\n".join(lines))

    def _pause(self, reason):
        """IMU 或關節回讀不能用：policy 暫停、慢慢回站姿 (受 MAX_STEP_RAD 限速)。恢復後 policy 從第 0 步重新開始。"""
        if self.panel.enabled:            # 終端機模式 log 不印在畫面上 → 暫停原因直接顯示在狀態列
            self._status(f"[暫停] policy 暫停、回到站姿：{reason}")
        if not self.paused:
            self.get_logger().warning(f"[暫停] policy 暫停、回到站姿：{reason}")
        else:
            self.get_logger().warning(f"[暫停] {reason}", throttle_duration_sec=1.0)
        self.paused = True
        self.ctrl.reset()
        self._publish(self.mapper.q_to_ticks(self._clip(Q_STAND)), "pause")

    def _sensor_values(self):
        """回傳 (ang_vel, gravity, q, dq)。IMU / 關節回讀用最新一筆 (呼叫前 _imu_problem / _joint_problem
        已確認夠新)；沒開的用假設值。"""
        if self.imu is not None:
            _, ang_vel, gravity, _, _ = self.imu_latest
        else:
            ang_vel = np.zeros(3, np.float32)
            gravity = np.array([0.0, 0.0, -1.0], np.float32)
        if JOINT_OBS_MODE == "feedback":
            _, _, q, dq = self.joint_latest
            q = q.copy()
            dq = (self.joint_vel_latest[1] if JOINT_VEL_SOURCE == "motor" else dq).copy()
        elif JOINT_OBS_MODE == "loopback":
            q = self.q_sent.copy()
            dq = (self.q_sent - self.q_sent_prev) / POLICY_DT
        else:                                    # "nominal"
            q = Q_STAND.copy()
            dq = np.zeros(12, np.float32)
        return ang_vel, gravity, q, dq

    def _clip(self, q):
        """安全限制本體：夾住單步變化量和偏離站姿的量。"""
        if MAX_STEP_RAD > 0:
            q = np.clip(q, self.q_sent - MAX_STEP_RAD, self.q_sent + MAX_STEP_RAD)
        if MAX_DEV_RAD > 0:
            q = np.clip(q, Q_STAND - MAX_DEV_RAD, Q_STAND + MAX_DEV_RAD)
        return q

    def _limit(self, q_target):
        """安全限制 (+ 腳底水平修正)。回傳 (最後要送的目標角, 被安全限制改到的關節名稱)。

        FLAT_FEET 時的順序：
          1. 髖、膝照 policy 的輸出，先過安全限制
          2. 腳踝由「夾過的」髖、膝算出來 → 腳底水平
          3. 腳踝再過一次安全限制 (安全優先：腳踝如果被夾，那一步腳底會有一點點傾斜，log 看得到)
        """
        q_t = q_target.astype(np.float64)
        if FLAT_FEET:
            q_t = flatten_feet(q_t)                 # 「理想」的目標：腳踝跟著 policy 的髖、膝
            q = flatten_feet(self._clip(q_t))       # 1 + 2
            q2 = self._clip(q)                      # 3
            hit = [LEG_JOINT_NAMES[j] for j in range(12)
                   if (j % 6 < 4 and abs(q[j] - q_t[j]) > 1e-6) or (j % 6 >= 4 and abs(q2[j] - q[j]) > 1e-6)]
            q = q2
        else:
            q = self._clip(q_t)
            hit = [LEG_JOINT_NAMES[j] for j in range(12) if abs(q[j] - q_t[j]) > 1e-6]
        return q.astype(np.float32), hit

    def _publish(self, ticks, stage):
        """stage = "hold" / "pause" / "policy" / "replay"，只記在 CSV 裡，畫波形時標背景色用。"""
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = [str(m) for m in ALL_IDS]                       # '9', '10', ..., '21'
        msg.position = [float(ticks[m]) for m in ALL_IDS]          # 刻度
        self.pub.publish(msg)
        if self.csv_w is not None:
            meas = ([self.joint_latest[1][m] for m in LEG_MOTOR_IDS] if self.joint_latest is not None
                    else [""] * len(LEG_MOTOR_IDS))
            cmd = self.cmd_used if stage == "policy" else np.zeros(3)
            self.csv_w.writerow([f"{time.monotonic() - self.t0:.4f}", stage] + [ticks[m] for m in ALL_IDS] + meas
                                + imu_csv_values(self.imu_latest, self.imu_gyr_raw, time.monotonic())
                                + [f"{float(v):g}" for v in cmd])
            if self.n % 50 == 0:
                self.csv_f.flush()
        # 記下實際送出的角度 (刻度反算，含 1 刻度的取整誤差)，下一步當作「馬達位置」
        self.q_sent_prev = self.q_sent if self.q_sent is not None else None
        self.q_sent = self.mapper.ticks_to_q(ticks)
        if self.q_sent_prev is None:
            self.q_sent_prev = self.q_sent.copy()
        self.n += 1

    # ---------------------------------------------------------------------------------
    def _load_replay(self):
        """讀 record_sim_ticks.py 的 CSV → (N, 12) 的 Isaac 關節角。
        從 t > REPLAY_SKIP_S 之後第一個相位 0 開始，取整數個步態週期 (30 步)，循環時才接得起來。"""
        with open(REPLAY_CSV) as f:
            rows = [r for r in csv.DictReader(f) if float(r["t"]) > REPLAY_SKIP_S]
        start = next(i for i, r in enumerate(rows) if float(r["phase"]) == 0.0)
        n_per = int(round(0.6 / POLICY_DT))
        rows = rows[start:]
        rows = rows[:len(rows) // n_per * n_per]
        if not rows:
            raise ValueError(f"{REPLAY_CSV} 在 t > {REPLAY_SKIP_S}s 之後不到一個完整週期")
        q = np.array([self.mapper.ticks_to_q({m: int(r[f"act_ID{m}"]) for m in LEG_MOTOR_IDS}) for r in rows])
        self.get_logger().info(f"[REPLAY] 讀入 {REPLAY_CSV}：{len(q)} 步 ({len(q) // n_per} 個週期)，循環重播")
        return q.astype(np.float32)

    def _step_replay(self):
        """階段 2 (replay)：送模擬的實際關節角，只過安全限制。"""
        k = self.k_replay
        if self.run_steps and k >= self.run_steps:
            self.get_logger().info(f"[REPLAY] 已跑 {RUN_S:.1f} 秒，停止發布 (馬達停在最後一筆位置)")
            self.done = True
            self.timer.cancel()
            return
        q_t = self.replay[k % len(self.replay)].astype(np.float64)
        q_cmd = self._clip(q_t)
        hit = [LEG_JOINT_NAMES[j] for j in range(12) if abs(q_cmd[j] - q_t[j]) > 1e-6]
        self.n_clipped += len(hit)
        if hit:
            self.get_logger().warning(f"[安全限制] 夾住: {', '.join(hit)}", throttle_duration_sec=1.0)
        ticks = self.mapper.q_to_ticks(q_cmd)
        self._publish(ticks, "replay")
        self.k_replay += 1
        if LOG_EVERY and k % LOG_EVERY == 0:
            self._status(
                f"[REPLAY] t={k * POLICY_DT:6.2f}s k={k:5d} 相位={(k % 30) / 30:.3f} | "
                f"腳底傾斜(度)={np.round(np.degrees(foot_tilt(q_cmd)), 1).tolist()} "
                f"被夾累計={self.n_clipped} | 刻度ID10-21={[ticks[m] for m in LEG_MOTOR_IDS]}")

    def _read_keyboard(self, now):
        """每 20 ms 讀一次鍵盤 (HOLD 時也讀，按鍵才不會積在緩衝區)。按鍵狀態改變時印一行。"""
        key = self.keyboard.update(self.term.read(), now)
        self.cmd = self.keyboard.cmd()
        if key == self.key:
            return
        self.key = key
        if self.panel.enabled:
            return                        # 終端機模式：指令已經顯示在最上面的 [POLICY] 狀態，不另外印 [鍵盤] 行
        c = self.cmd
        what = f"{key_label(key)} → vx={c[0]:+.2f} vy={c[1]:+.2f} wz={c[2]:+.2f}" if key else "放開 → 站立"
        if self.n < self.hold_steps or self.ctrl.k < self.policy_stand_steps:
            what += " (還在 HOLD / 先站，站完才會照指令動)"
        elif self.paused:
            what += " (policy 暫停中，不會動)"
        self.get_logger().info(f"[鍵盤] {what}")

    def _on_timer(self):
        if self.done:
            return
        now = time.monotonic()
        if self.t0 is None:
            self.t0 = now
        if self.t_last is not None:
            self.dts.append(now - self.t_last)
        self.t_last = now
        if self.keyboard is not None:
            self._read_keyboard(now)

        # 階段 1: HOLD — 送理想站姿 (= Q_STAND 換成刻度)
        if self.n < self.hold_steps:
            self._publish(self.mapper.q_to_ticks(Q_STAND), "hold")
            if self.n == 1:
                self.get_logger().info(f"[HOLD] 送理想站姿 {HOLD_S:.1f} 秒")
            if self.n == self.hold_steps:
                self.get_logger().info(f"[HOLD] 完成，開始 {SOURCE}")
                self.ctrl.reset()
                self.q_sent_prev = self.q_sent.copy()      # 站姿靜止 → 速度 0
                self.dts.clear()
            return

        # 階段 2: POLICY
        if self.q_sent is None:                              # HOLD_S = 0 時直接從站姿開始
            self.q_sent = Q_STAND.copy()
            self.q_sent_prev = Q_STAND.copy()
        if self.replay is not None:
            self._step_replay()
            return
        k = self.ctrl.k
        if self.run_steps and k >= self.run_steps:
            self.get_logger().info(f"[POLICY] 已跑 {RUN_S:.1f} 秒，停止發布 (馬達停在最後一筆位置)")
            self.done = True
            self.timer.cancel()
            return
        problem = None
        if self.imu is not None:
            problem = self._imu_problem(starting=(k == 0))
        if problem is None and JOINT_OBS_MODE == "feedback":
            problem = self._joint_problem(starting=(k == 0))
        if problem:
            self._pause(problem)
            return
        if self.paused:
            self.get_logger().info("[暫停] IMU / 關節回讀正常了，policy 從第 0 步重新開始")
            self.paused = False
        ang_vel, gravity, q, dq = self._sensor_values()
        t1 = time.perf_counter()
        if k < self.policy_stand_steps:                      # 先站 (= 訓練時 episode 開頭的站立)
            self.cmd_used = self.cmd_zero
            q_target, info = self.ctrl.step(self.cmd_zero, ang_vel, gravity, q, dq, march=False)
        else:
            if k == self.policy_stand_steps and self.policy_stand_steps > 0:
                if self.keyboard is not None:
                    self.get_logger().info(f"[POLICY] 站完 {POLICY_STAND_S:.1f}s，可以用鍵盤操作了 (WASD 移動、QE 轉)")
                else:
                    self.get_logger().info(f"[POLICY] 站完 {POLICY_STAND_S:.1f}s，換成指令 "
                                           f"vx={CMD_VX} vy={CMD_VY} wz={CMD_WZ} march={CMD_MARCH}")
            self.cmd_used = self.cmd
            q_target, info = self.ctrl.step(self.cmd, ang_vel, gravity, q, dq, march=self.march)
        self.infer_ms.append((time.perf_counter() - t1) * 1000)
        q_cmd, hit = self._limit(q_target)
        self.n_clipped += len(hit)
        if hit:
            self.get_logger().warning(f"[安全限制] 夾住: {', '.join(hit)}", throttle_duration_sec=1.0)
        ticks = self.mapper.q_to_ticks(q_cmd)
        self._publish(ticks, "policy")

        if LOG_EVERY and k % LOG_EVERY == 0:
            dts = np.array(self.dts[-LOG_EVERY:]) * 1000 if self.dts else np.array([np.nan])
            # 只顯示精簡狀態 (完整數值在 CSV)；IMU 只印前傾 / 右傾
            imu = ""
            if self.imu is not None and self.imu_latest is not None:
                fwd, right = np.degrees(self.imu_latest[3])
                imu = f" | IMU 前傾{fwd:+5.1f}° 右傾{right:+5.1f}°"
            self._status(
                f"[POLICY] t={k * POLICY_DT:6.2f}s 相位={info['phase']:.3f} "
                f"{'站立' if info['standing'] else '擺動腳=' + info['swing']} "
                f"指令=[{self.cmd_used[0]:+.2f},{self.cmd_used[1]:+.2f},{self.cmd_used[2]:+.2f}] | "
                f"迴圈 平均{np.nanmean(dts):5.1f}ms 最大{np.nanmax(dts):5.1f}ms | "
                f"推論{np.mean(self.infer_ms[-LOG_EVERY:]):.2f}ms" + imu)


def _ensure_ws_sourced():
    """找不到 tku_msgs → 用 bash 先 source ROS2_WS 再重新啟動自己一次 (環境變數防止無限重啟)。"""
    import importlib.util
    if importlib.util.find_spec("tku_msgs") is not None or os.environ.get("KID2026_WS_SOURCED") == "1":
        return
    setup = os.path.join(ROS2_WS, "install", "setup.bash")
    if not os.path.isfile(setup):
        print(f"[kid2026] 找不到 {setup}，不自動 source")
        return
    if not StatusPanel.usable():          # 終端機模式不印，畫面只留狀態列
        print(f"[kid2026] 自動 source {setup} 後重新啟動", flush=True)
    env = dict(os.environ, KID2026_WS_SOURCED="1")
    os.execvpe("bash", ["bash", "-c", f'source "{setup}" && exec "$0" "$@"',
                        sys.executable, os.path.abspath(__file__), *sys.argv[1:]], env)


def main():
    # 終端機模式：畫面只留最上面的狀態列，ROS log 不印到畫面 (照樣寫進 ~/.ros/log/ 的 log 檔)
    quiet = StatusPanel.usable()
    rclpy.init(args=["--ros-args", "--disable-stdout-logs"] if quiet else None)
    node = Kid2026Node()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if getattr(node, "panel", None):
            node.panel.close()            # 還原捲動區，結束訊息接在狀態下面
        if getattr(node, "term", None):
            node.term.restore()           # 先還原終端機，後面的訊息和之後打字才正常
        say = print if quiet else node.get_logger().info     # 終端機模式 log 不上畫面，結束訊息用 print
        if IMU_CHECK:
            say(f"結束：共收到 {node.imu_count} 筆 IMU")
        elif FEEDBACK_CHECK:
            say(f"結束：共收到 {node.joint_count} 筆關節回讀")
        else:
            say(f"結束：共發布 {node.n} 筆 (policy {node.ctrl.k} 步)")
        if getattr(node, "csv_f", None):
            node.csv_f.close()
            say(f"刻度記錄已存檔: {node.csv_f.name}  (看波形: python3 plot_ticks.py {node.csv_f.name})")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    if IMU_MODE == "on":
        _ensure_ws_sourced()
    main()