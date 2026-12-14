#!/usr/bin/env python3
"""E0-c / V5: command -> sensor delay (plan E0-c: torque pulses and the
cross-correlation of the command torque and the sensor signal; target < 10 ms).

  python3 tools/sensor_delay.py <trial folder>   (run_trial --ctrl PULSE; works on any trial)

Time base: the command of tick k is sent at t_actual[k] and held until the next
one; a sensor value is placed at its CAN arrival time t_actual - sensor_age, the
driver reply (effort, its measured current torque) at t_actual - motor_age.
All three go on a 0.1 ms grid (command: zero-order hold; sensor, effort: linear
between arrivals), the mean is removed and the same zero-phase low-pass
(4th-order Butterworth, 100 Hz, below the 300-340 Hz sensor noise) is applied to
all, so the filter shifts none of them against another.
Delay = lag of the largest |cross-correlation| with the command (parabolic
interpolation), over the whole record and per pulse (window from 0.1 s before
to 0.4 s after each pulse start). The sensor is the link-side torque, so its
delay also contains the drive and the gear/link dynamics; the effort gives the
driver delay D alone (identified 2.57-2.65 ms), and sensor - effort is the part
after the driver.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.signal import butter, correlate, filtfilt

GRID = 1e-4          # s
MAX_LAG = 0.05       # s, searched lags 0 .. 50 ms (and a little below 0)
TARGET = 0.010       # s, plan E0-c


def arrivals(t_tick, age_us, values, count):
    """Unique samples placed at their arrival time."""
    ta = t_tick - age_us * 1e-6
    keep = np.r_[True, np.diff(count) != 0] & np.isfinite(ta) & np.isfinite(values)
    ta, v = ta[keep], values[keep]
    order = np.argsort(ta)
    return ta[order], v[order]


def lag_of_peak(x, y):
    """Lag (s) by which y follows x, from the largest |xcorr|; sign of the peak."""
    c = correlate(y, x, mode="full", method="fft")
    lags = np.arange(-len(x) + 1, len(y)) * GRID
    sel = (lags >= -0.005) & (lags <= MAX_LAG)
    c, lags = c[sel], lags[sel]
    i = int(np.argmax(np.abs(c)))
    frac = 0.0
    if 0 < i < len(c) - 1:
        a, b, d = abs(c[i - 1]), abs(c[i]), abs(c[i + 1])
        den = a - 2 * b + d
        frac = 0.5 * (a - d) / den if den != 0 else 0.0
    return lags[i] + frac * GRID, np.sign(c[i])


def main():
    folder = Path(sys.argv[1])
    meta = yaml.safe_load((folder / "meta.yaml").read_text())
    d = pd.read_csv(folder / "data.csv", comment="#")
    t = d["t_actual"].to_numpy()
    cmd = d["tau_sent"].to_numpy()
    ts, s = arrivals(t, d["sensor_age_us"].to_numpy(), d["sensor_raw"].to_numpy(), d["sensor_count"].to_numpy())
    te, e = arrivals(t, d["motor_age_us"].to_numpy(), d["effort"].to_numpy(), d["motor_count"].to_numpy())

    g = np.arange(max(t[0], ts[0], te[0]), min(t[-1], ts[-1], te[-1]), GRID)
    idx = np.clip(np.searchsorted(t, g, side="right") - 1, 0, len(t) - 1)
    c_g = cmd[idx]                       # zero-order hold from the send time
    s_g = np.interp(g, ts, s)
    e_g = np.interp(g, te, e)
    b, a = butter(4, 100.0 / (0.5 / GRID))
    c_g, s_g, e_g = (filtfilt(b, a, x - x.mean()) for x in (c_g, s_g, e_g))

    ls, sg_s = lag_of_peak(c_g, s_g)
    le, sg_e = lag_of_peak(c_g, e_g)
    print(f"{folder.name}: {meta.get('controller')} load {meta.get('load')}, {g[-1] - g[0]:.1f} s, "
          f"code {str(meta.get('code_hash', ''))[:12]}")
    print(f"  sensor frames used {len(ts)}, driver replies {len(te)}")
    print(f"  whole record: command -> effort (driver) {le * 1e3:.2f} ms, "
          f"command -> sensor {ls * 1e3:.2f} ms (sign {sg_s:+.0f}), sensor - effort {(ls - le) * 1e3:.2f} ms")

    # per pulse: windows at the rising edges of |command| (PULSE trials)
    u = d["u_pulse"].to_numpy() if "u_pulse" in d else None
    per_s, per_e = [], []
    if u is not None:
        on = np.where((np.abs(u[1:]) > 0) & (u[:-1] == 0))[0] + 1
        for k in on:
            w = (g >= t[k] - 0.1) & (g < t[k] + 0.4)
            if w.sum() < 100:
                continue
            per_s.append(lag_of_peak(c_g[w], s_g[w])[0])
            per_e.append(lag_of_peak(c_g[w], e_g[w])[0])
    if per_s:
        ps, pe = np.array(per_s) * 1e3, np.array(per_e) * 1e3
        print(f"  per pulse ({len(ps)}): sensor {ps.mean():.2f} +- {ps.std():.2f} ms "
              f"(min {ps.min():.2f}, max {ps.max():.2f}); effort {pe.mean():.2f} +- {pe.std():.2f} ms; "
              f"sensor - effort {(ps - pe).mean():.2f} ms")
        worst = max(ls, ps.max() * 1e-3)
    else:
        worst = ls
    print(f"  plan E0-c target: command -> sensor < {TARGET * 1e3:.0f} ms")
    print("PASSED" if worst < TARGET else "FAILED")


if __name__ == "__main__":
    main()
