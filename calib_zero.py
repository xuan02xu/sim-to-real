# -*- coding: utf-8 -*-
"""
calib_zero.py — 量腿部 12 顆馬達的「零點刻度」ZERO_TICKS (= Isaac / URDF 關節角 0 rad 時的實機刻度)

執行:  python3 calib_zero.py          (設定寫在下面，不用帶參數)
停止:  Ctrl+C → 印出最後 SAMPLE_S 秒的平均，整行貼到 kid2026_core.py 的 ZERO_TICKS

★ 這支程式只「讀」/joint_states，不會發任何馬達指令。

步驟:
  1. 開 driver_node.py (要有 /joint_states)，把機器人吊起來 (腳離地)。
  2. 關掉腿部扭力 (跟 kid2026_node.py 的 FEEDBACK_CHECK 一樣，用 /set_torque)。
  3. 用手把兩隻腳擺成 Isaac 的 0 rad 姿勢 (= URDF 全部 0 rad 的圖 tick2048.png)：
       hip yaw     : 腳尖朝正前方
       hip roll    : 從正面看，大腿垂直向下 (不外張、不內收)
       hip pitch   : 從側面看，大腿垂直向下
       膝          : 完全打直
       ankle pitch : 腳掌跟小腿垂直 (腿垂直時腳掌水平)
       ankle roll  : 腳掌左右水平
     建議用一塊平板同時貼住兩隻腳底，比較容易讓腳掌水平、兩腳一樣。
  4. 擺好後「不要動」，看畫面上每顆的 std (抖動) 降到 1 刻度左右，按 Ctrl+C。
  5. 把最後印出的 ZERO_TICKS = {...} 整行貼到 kid2026_core.py，取代舊的那一行。
  6. 重開 kid2026_node.py，它開頭會印每顆的零點和算出來的站姿刻度；
     先用 HOLD 讓實機站姿跟模擬的 Q_STAND 比對 (兩腳掌中心約 10 cm、腳掌水平)。
"""
import os
import sys
import time
from collections import deque

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from kid2026_core import (DIR, LEG_JOINT_NAMES, LEG_MOTOR_IDS, SIGN, TPR, ZERO_TICKS,  # noqa: E402
                          zero_ticks_from_samples)

# =====================================================================================
# 設定
# =====================================================================================
JOINT_STATES_TOPIC = "/joint_states"   # driver_node.py 發的實際位置 (刻度)，name = 馬達 ID 字串
SAMPLE_S = 2.0                         # 用最後幾秒的資料算平均
PRINT_EVERY_S = 0.5
STILL_STD_TICKS = 2.0                  # std 超過這個 = 手還在動，最後會警告


class CalibZero(Node):
    def __init__(self):
        super().__init__("kid2026_calib_zero")
        self.buf = deque()          # (收到的時間, {ID: 刻度})
        self.count = 0
        self.create_subscription(JointState, JOINT_STATES_TOPIC, self._cb, 10)
        self.create_timer(PRINT_EVERY_S, self._print)
        self.get_logger().warning("只讀 /joint_states，不發馬達指令。關扭力、把腿擺成 0 rad 姿勢後按 Ctrl+C。")

    def _cb(self, msg):
        ticks = {}
        for name, v in zip(msg.name, msg.position):
            try:
                m = int(name)
            except ValueError:
                continue
            if m in LEG_MOTOR_IDS:
                ticks[m] = float(v)
        if len(ticks) != len(LEG_MOTOR_IDS):
            return                  # 這一筆缺馬達，略過
        now = time.monotonic()
        self.buf.append((now, ticks))
        self.count += 1
        while self.buf and now - self.buf[0][0] > SAMPLE_S:
            self.buf.popleft()

    def result(self):
        if not self.buf:
            return None
        return zero_ticks_from_samples([t for _, t in self.buf])

    def _print(self):
        r = self.result()
        if r is None:
            self.get_logger().info(f"還沒收到完整的 {JOINT_STATES_TOPIC} (12 顆腿部馬達都要有)")
            return
        mean, std = r
        lines = [f"共 {self.count} 筆，最近 {SAMPLE_S:.0f}s 平均 {len(self.buf)} 筆   "
                 f"「舊零點差」= 現在姿勢在舊 ZERO_TICKS 換算下是幾度 (擺得正確時就是舊零點的誤差)"]
        for j, m in enumerate(LEG_MOTOR_IDS):
            g = DIR[m] * SIGN[j]
            old_deg = np.degrees((mean[m] - ZERO_TICKS[m]) / (g * TPR))
            flag = "  ← 還在動" if std[m] > STILL_STD_TICKS else ""
            lines.append(f"   ID{m:2d} {LEG_JOINT_NAMES[j]:20s} 平均 {mean[m]:7.1f}  std {std[m]:4.1f}  "
                         f"舊零點 {ZERO_TICKS[m]:7.1f}  舊零點差 {old_deg:+6.1f}°{flag}")
        self.get_logger().info("\n".join(lines))


def format_zero_ticks(mean):
    """{ID: float} → 可以直接貼進 kid2026_core.py 的一行 (左右腳各一行)。"""
    left = ", ".join(f"{m}: {mean[m]:.1f}" for m in LEG_MOTOR_IDS[:6])
    right = ", ".join(f"{m}: {mean[m]:.1f}" for m in LEG_MOTOR_IDS[6:])
    return f"ZERO_TICKS = {{{left},\n              {right}}}   # [{time.strftime('%Y-%m-%d')} calib_zero.py 量測]"


def main():
    rclpy.init()
    node = CalibZero()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        r = node.result()
        if r is None:
            print("\n沒有收到資料，沒有結果。")
        else:
            mean, std = r
            moving = [m for m in LEG_MOTOR_IDS if std[m] > STILL_STD_TICKS]
            print("\n========== 貼到 kid2026_core.py (取代舊的 ZERO_TICKS) ==========")
            print(format_zero_ticks(mean))
            if moving:
                print(f"⚠️ 這幾顆在取樣期間還在動 (std > {STILL_STD_TICKS} 刻度)，建議重量：{moving}")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
