# -*- coding: utf-8 -*-
"""
amp_check.py — 馬達追蹤分析：指令角 (tick_*) vs 實際角 (meas_*)

用法:
    python3 amp_check.py logs/kid2026_20261022_*.csv               # 實機 log（kid2026_node.py 的 LOG_CSV）
    python3 amp_check.py sim_tracking.csv                          # 模擬 log（IsaacLab/scripts/kid/record_tracking.py）
    python3 amp_check.py --shift 5 --all logs/*.csv

只用 numpy + kid2026_core.py（刻度 ↔ 角度用同一個 TickMapper）。實機 log 和模擬 log 格式一樣，數字可以直接比。

算法：
  1. 只取 stage = policy、而且 meas_* 有值的列；預設只取「走路」的列（速度指令在站立死區外）。--all = 全部。
     連續的一段（時間沒有中斷、同一個 env）當一個片段；片段之間不配對。
  2. 實際角往後對齊 shift 步：指令[i] 跟 實際[i + shift] 比（扣掉延遲）。
  3. 每個關節：
       擺幅      = 角度的標準差（每個片段先減掉自己的平均，再合起來算 → 不同片段的站姿差不會被當成擺動）
       比值      = 實際擺幅 / 指令擺幅
       平均誤差  = mean(實際 − 指令)，帶正負號（膝 > 0 = 實際比指令多彎）
       誤差 RMS  = sqrt(mean((實際 − 指令)²))
       最佳延遲  = 0~MAX_LAG 步裡，讓誤差 RMS 最小的 shift（每個關節各自找）
  4. CSV 有 contact_L / contact_R（模擬才有）→ 再分「支撐腳 / 擺動腳」各算一次平均誤差和 RMS。
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from kid2026_core import LEG_MOTOR_IDS, POLICY_DT, STAND_ANG_THRESH, STAND_VEL_THRESH, TickMapper  # noqa: E402

NAMES = ["yaw", "roll", "pitch", "knee", "ank", "ankR"]
JOINTS = [f"{s}_{n}" for s in "LR" for n in NAMES]          # 順序 = LEG_MOTOR_IDS = contract.LEG_JOINT_NAMES
MAX_LAG = 25                    # 最佳延遲最多找到幾步（25 步 = 500 ms）


def load_segments(paths, walk_only):
    """回傳 [(cmd_q (T,12), meas_q (T,12), contact (T,2) 或 None), ...]，角度單位 rad。"""
    mapper = TickMapper()
    segs = []
    for path in paths:
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        has_contact = "contact_L" in rows[0]
        cur, last_t, last_env = [], None, None

        def flush():
            if len(cur) > MAX_LAG + 5:
                c = np.array([r[0] for r in cur]); m = np.array([r[1] for r in cur])
                k = np.array([r[2] for r in cur]) if has_contact else None
                segs.append((c, m, k))
            cur.clear()

        for r in rows:
            ok = r.get("stage") == "policy" and all(r.get(f"meas_{m}", "") != "" for m in LEG_MOTOR_IDS)
            if ok and walk_only and "cmd_vx" in r:
                v = np.array([float(r["cmd_vx"]), float(r["cmd_vy"])])
                ok = not (np.linalg.norm(v) < STAND_VEL_THRESH and abs(float(r["cmd_wz"])) < STAND_ANG_THRESH)
            t, env = float(r["t"]), r.get("env", "0")
            if not ok or (last_t is not None and t - last_t > 1.5 * POLICY_DT) or env != last_env:
                flush()
            if ok:
                q_cmd = mapper.ticks_to_q({m: float(r[f"tick_{m}"]) for m in LEG_MOTOR_IDS})
                q_meas = mapper.ticks_to_q({m: float(r[f"meas_{m}"]) for m in LEG_MOTOR_IDS})
                contact = [int(r["contact_L"]), int(r["contact_R"])] if has_contact else None
                cur.append((q_cmd, q_meas, contact))
            last_t, last_env = t, env
        flush()
    return segs


def paired(segs, shift):
    """指令[i] ↔ 實際[i + shift]，每個片段先減掉自己的平均。回傳 (cmd, meas, err, contact)，(N, 12) / (N, 2)。"""
    C, M, E, K = [], [], [], []
    for c, m, k in segs:
        n = len(c) - shift
        if n <= 0:
            continue
        cc, mm = c[:n], m[shift:shift + n]
        E.append(mm - cc)                                     # 誤差不減平均（要看系統性的偏差）
        C.append(cc - cc.mean(0)); M.append(mm - mm.mean(0))
        K.append(k[:n] if k is not None else None)
    has_k = all(k is not None for k in K) and K
    return (np.concatenate(C), np.concatenate(M), np.concatenate(E), np.concatenate(K) if has_k else None)


def main():
    ap = argparse.ArgumentParser(description="指令角 vs 實際角的追蹤分析")
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--shift", type=int, default=5, help="實際角往後對齊幾步（預設 5 = 100 ms）")
    ap.add_argument("--all", action="store_true", help="包含站立（速度指令在死區內）的列")
    a = ap.parse_args()
    segs = load_segments(a.csv, walk_only=not a.all)
    if not segs:
        sys.exit("沒有可以用的資料：需要 stage = policy、meas_* 有值" + ("、走路指令的列（--all 包含站立）" if not a.all else ""))
    C, M, E, K = paired(segs, a.shift)
    deg = np.degrees
    best = []
    for j in range(12):
        rms = [np.sqrt(np.mean(np.square(paired(segs, s)[2][:, j]))) for s in range(MAX_LAG + 1)]
        best.append(int(np.argmin(rms)))
    print(f"共 {len(C)} 步（{len(segs)} 段），實際延後 {a.shift} 步（{a.shift * POLICY_DT * 1000:.0f} ms）對齊"
          + ("" if a.all else "，只算走路"))
    if max(best) >= MAX_LAG:
        print(f"⚠️ 有關節的最佳延遲碰到搜尋上限 {MAX_LAG} 步：真正的延遲可能更長，或這段資料太短 / 指令跟實際對不起來")
    print(f"{'關節':8s} {'指令擺幅':>8s} {'實際擺幅':>8s} {'比值':>6s} {'平均誤差':>9s} {'誤差RMS':>8s} {'最佳延遲':>8s}")
    for j in range(12):
        sc, sm = C[:, j].std(), M[:, j].std()
        print(f"{JOINTS[j]:8s} {deg(sc):7.2f}° {deg(sm):7.2f}° {sm / max(sc, 1e-9):6.2f} "
              f"{deg(E[:, j].mean()):+8.2f}° {deg(np.sqrt(np.mean(E[:, j] ** 2))):7.2f}° {best[j] * POLICY_DT * 1000:6.0f} ms")
    if K is not None:
        print("\n支撐腳 / 擺動腳分開（contact = 這隻腳著地）：平均誤差 / 誤差 RMS")
        print(f"{'關節':8s} {'支撐 平均':>10s} {'支撐 RMS':>9s} {'擺動 平均':>10s} {'擺動 RMS':>9s} {'支撐比例':>8s}")
        for j in range(12):
            st = K[:, 0 if j < 6 else 1].astype(bool)
            e = E[:, j]
            f = lambda x: (deg(x.mean()), deg(np.sqrt(np.mean(x ** 2)))) if len(x) else (np.nan, np.nan)
            (ma, ra), (mb, rb) = f(e[st]), f(e[~st])
            print(f"{JOINTS[j]:8s} {ma:+9.2f}° {ra:8.2f}° {mb:+9.2f}° {rb:8.2f}° {st.mean() * 100:7.0f}%")


if __name__ == "__main__":
    main()
