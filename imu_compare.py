# -*- coding: utf-8 -*-
"""
imu_compare.py — 實機 vs 模擬的 IMU 波形比較（policy 看到的那份 IMU 觀測）

用法:
    python3 imu_compare.py --real logs/kid2026_20261022_144323.csv --sim logs/sim_tracking_xxx.csv
    python3 imu_compare.py --real logs/kid2026_20261022_14*.csv --sim logs/sim_tracking_xxx.csv --win 6 --show

模擬 CSV 由 IsaacLab/scripts/kid/record_tracking.py 產生（指令要跟實機一樣）。只用 numpy + matplotlib。

比較的訊號（座標都是 base_link：+X 右、+Y 前、+Z 上；跟 policy 的觀測一樣）：
    angvel_x    繞右軸的角速度 = 前後點頭（+ = 抬頭 / 往後仰）       rad/s
    angvel_y    繞前軸的角速度 = 左右側倒（+ = 往右倒）               rad/s
    angvel_z    繞上軸的角速度 = 轉向（+ = 俯視逆時針 / 左轉）          rad/s
    imu_fwd_deg   前傾角（由 grav 算）                                 度
    imu_right_deg 右傾角                                               度
    yaw         機身朝向，相對「開始走路」那一刻（+ = 左轉）            度
只取走路的列（stage = policy、速度指令在站立死區外），時間 0 = 開始走路。

輸出：
  * 終端機：每個訊號的 平均 / 擺幅（標準差）/ 主頻率，yaw 的漂移速度（度/秒）
  * PNG：左邊 = 前 --win 秒的波形疊圖（橘 = 實機、藍 = 模擬），右邊 = 頻譜（灰線 = 步態頻率）
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from kid2026_core import GAIT_PERIOD, POLICY_DT, STAND_ANG_THRESH, STAND_VEL_THRESH  # noqa: E402

SIGNALS = [  # (欄位, 標題, 單位)
    ("angvel_x", "角速度 x（前後點頭，+ = 後仰）", "rad/s"),
    ("angvel_y", "角速度 y（左右側倒，+ = 右倒）", "rad/s"),
    ("angvel_z", "角速度 z（轉向，+ = 左轉）", "rad/s"),
    ("imu_fwd_deg", "前傾角", "°"),
    ("imu_right_deg", "右傾角", "°"),
    ("yaw", "朝向（相對開始走路）", "°"),
]


def load(path, env=None):
    """回傳走路片段的 list：每段 = dict(欄位 → (T,) array)，含 t（從 0 開始）。"""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or "angvel_x" not in rows[0]:
        sys.exit(f"{path} 沒有 IMU 欄位（模擬 CSV 要用新版 record_tracking.py 重錄）")
    segs, cur, last_t, last_env = [], [], None, None

    def flush():
        if len(cur) > 25:
            d = {k: np.array([float(r[k]) for r in cur]) for k, _, _ in SIGNALS if k != "yaw"}
            t = np.array([float(r["t"]) for r in cur])
            d["t"] = t - t[0]
            y = np.array([float(r["raw_yaw"]) for r in cur])
            d["yaw"] = np.degrees(np.unwrap(np.radians(y - y[0])))     # 跨過 ±180° 也連續
            segs.append(d)
        cur.clear()

    for r in rows:
        e = r.get("env", "0")
        if env is not None and e != env:
            continue
        ok = r.get("stage") == "policy" and r.get("angvel_x", "") != ""
        if ok:
            v = np.hypot(float(r["cmd_vx"]), float(r["cmd_vy"]))
            ok = not (v < STAND_VEL_THRESH and abs(float(r["cmd_wz"])) < STAND_ANG_THRESH)
        t = float(r["t"])
        if not ok or (last_t is not None and t - last_t > 1.5 * POLICY_DT) or e != last_env:
            flush()
        if ok:
            cur.append(r)
        last_t, last_env = t, e
    flush()
    return segs


def spectrum(x, dt):
    """去掉平均和線性趨勢後的振幅頻譜。回傳 (頻率 Hz, 振幅)。"""
    n = len(x)
    t = np.arange(n)
    x = x - np.polyval(np.polyfit(t, x, 1), t)
    a = np.abs(np.fft.rfft(x * np.hanning(n))) * 2.0 / (n * 0.5)
    return np.fft.rfftfreq(n, dt), a


def stats(segs, key):
    """(平均, 擺幅 = 每段去平均後的標準差, 主頻率 Hz, 漂移 單位/s)"""
    x = np.concatenate([s[key] for s in segs])
    dev = np.concatenate([s[key] - s[key].mean() for s in segs]) if key != "yaw" else None
    longest = max(segs, key=lambda s: len(s["t"]))
    f, a = spectrum(longest[key], POLICY_DT)
    band = f > 0.3
    peak = f[band][np.argmax(a[band])]
    drift = np.mean([np.polyfit(s["t"], s[key], 1)[0] for s in segs])
    return x.mean(), (dev.std() if dev is not None else np.nan), peak, drift


def main():
    ap = argparse.ArgumentParser(description="實機 vs 模擬的 IMU 波形比較")
    ap.add_argument("--real", nargs="+", required=True, help="實機 log（kid2026_*.csv）")
    ap.add_argument("--sim", required=True, help="模擬 log（record_tracking.py 的 sim_tracking_*.csv）")
    ap.add_argument("--sim_env", default=None, help="畫模擬的哪一台（例如 0_0），預設第一段；統計用全部")
    ap.add_argument("--win", type=float, default=4.0, help="波形圖畫前幾秒")
    ap.add_argument("--out", default=None, help="PNG 路徑（預設跟模擬 CSV 同資料夾的 imu_compare.png）")
    ap.add_argument("--show", action="store_true", help="另外開互動視窗")
    a = ap.parse_args()

    real = [s for p in a.real for s in load(p)]
    sim = load(a.sim)
    if not real or not sim:
        sys.exit("沒有走路的資料（stage = policy、指令在站立死區外、IMU 欄位有值）")
    sim_plot = load(a.sim, a.sim_env)[0] if a.sim_env else sim[0]

    print(f"實機 {sum(len(s['t']) for s in real)} 步（{len(real)} 段）、模擬 {sum(len(s['t']) for s in sim)} 步（{len(sim)} 段）"
          f"，步態頻率 {1 / GAIT_PERIOD:.2f} Hz")
    print(f"{'訊號':14s} {'平均 實機':>10s} {'平均 模擬':>10s} {'擺幅 實機':>10s} {'擺幅 模擬':>10s} {'比值':>6s} "
          f"{'主頻 實機':>9s} {'主頻 模擬':>9s}")
    for key, title, unit in SIGNALS:
        mr, sr, fr, dr = stats(real, key)
        ms, ss, fs, ds = stats(sim, key)
        if key == "yaw":
            print(f"{'yaw 漂移':14s} {dr:+8.2f}°/s {ds:+8.2f}°/s   （直走指令時應該接近 0；+ = 往左偏）")
            continue
        print(f"{key:14s} {mr:+10.3f} {ms:+10.3f} {sr:10.3f} {ss:10.3f} {sr / max(ss, 1e-9):6.2f} {fr:7.2f}Hz {fs:7.2f}Hz")
    age = []
    for p in a.real:
        with open(p, newline="") as f:
            age += [float(r["imu_age_ms"]) for r in csv.DictReader(f) if r.get("imu_age_ms", "") != "" and r["stage"] == "policy"]
    if age:
        print(f"實機 IMU 資料的新舊（imu_age_ms）：中位 {np.median(age):.0f} ms、90% {np.percentile(age, 90):.0f} ms、最大 {max(age):.0f} ms")

    import matplotlib
    if not a.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for fp in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"):
        if os.path.exists(fp):
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False

    r0 = max(real, key=lambda s: len(s["t"]))
    fig, axes = plt.subplots(len(SIGNALS), 2, figsize=(15, 2.3 * len(SIGNALS)), gridspec_kw={"width_ratios": [3, 1]})
    for row, (key, title, unit) in enumerate(SIGNALS):
        ax, axf = axes[row]
        for d, name, c in ((r0, "實機", "tab:orange"), (sim_plot, "模擬", "tab:blue")):
            m = d["t"] <= a.win
            ax.plot(d["t"][m], d[key][m], color=c, lw=1.3, label=name, drawstyle="steps-post")
            f, amp = spectrum(d[key], POLICY_DT)
            axf.plot(f, amp, color=c, lw=1.2, label=name)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_ylabel(unit)
        ax.grid(alpha=0.3)
        axf.axvline(1 / GAIT_PERIOD, color="gray", lw=0.8, ls="--")
        axf.set_xlim(0, 5)
        axf.grid(alpha=0.3)
        if row == 0:
            ax.legend(loc="upper right")
            axf.set_title("頻譜（灰線 = 步態頻率）", fontsize=10, loc="left")
    axes[-1, 0].set_xlabel("開始走路後的時間 [s]")
    axes[-1, 1].set_xlabel("頻率 [Hz]")
    fig.tight_layout()
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.sim)), "imu_compare.png")
    fig.savefig(out, dpi=110)
    print(f"圖存到 {out}")
    if a.show:
        plt.show()


if __name__ == "__main__":
    main()
