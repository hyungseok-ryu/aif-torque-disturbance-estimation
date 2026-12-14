#!/usr/bin/env python3
"""Supplementary analyses of plan section 7 on the E1 trials (analysis code, outside the code hash).

  python3 code/analysis/analyze_extra.py
  -> data_r1/analysis/results/E1_regression.csv      gravity / inertia / friction coefficients per sine trial
     data_r1/analysis/results/E1_friction_bins.csv   actuator friction (command - sensor) by velocity bin
     data_r1/analysis/results/E1_sensitivity.csv     estimation error with I_1 instead of M_hat, NDOB with F_hat x0.8/x1.2

Same conventions as analyze_all.py (one 6 Hz zero-phase filter, tau_meas = -(sensor_raw - zero)).
- Regression (plan 7 "gravity coefficient", R3-3): over the sine evaluation window, samples with |theta'| > 0.05
  rad/s, LP[y] = K sin(theta) + I theta'' + F_c sgn(theta') + b theta' + c0 for y = tau_meas (link side) and
  y = effort (driver torque: link side + rotor inertia + actuator friction).
- Friction (R3-4, R3-16): mean of LP[tau_motor - tau_meas] per velocity bin and sign = actuator friction as the
  drive sees it (plus the rotor inertia term J_r theta'', <= 0.0126 * 0.62 = 0.008 N*m on the sine), against
  F_hat at the same velocity.
- Sensitivity: (i) reference with the link inertia I_1 = 0.0308 kg m^2 (geometry; sensor regression 0.031)
  instead of M_hat = 0.0399 (R3-3); estimates on their own runs from the log (C3: tau_hat_d, C4: a - mu_v);
  (ii) NDOB replayed with F_hat scaled by 0.8 and 1.2 on the C3 runs (plan 7, R3-16).
- Delay is not computed per run: on the slow E1 trajectories the cross-correlation of command and sensor has no
  defined peak (it lay on the search limit) and their difference is dominated by friction; the delay is the E0-c
  pulse measurement (tools/sensor_delay.py, 6.5 ms).
"""
import copy
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_all import NAME, OUT, ROOT, friction, load, lp, replay_ndob, rms, windows

I1 = 0.0308
BINS = [0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8]


def main():
    reg, fb, sens = [], [], []
    n = 0
    for f in sorted(ROOT.glob("2026*/E1_*")):
        mm = NAME.match(f.name)
        if not mm:
            continue
        exp, ld, ctrl, var, traj, rep = mm.groups()
        p, meta, d = load(f)
        dt = 1.0 / p["rig"]["control_hz"]
        m = p["model"]
        M = m["m1"] * m["L"] ** 2 / 3
        t, th = d["t"], d["theta"]
        w = windows(p, t, traj)
        dthf = lp(d["dtheta"])
        ddth = np.gradient(dthf, t)
        tau_meas = -(d["sensor_raw"] - float(meta["sensor_zero"]))
        G = m["m1"] * m["g"] * m["c"] * np.sin(th)
        info = {"trial": f.name, "load": ld, "ctrl": ctrl, "traj": traj, "rep": int(rep)}

        n += 1

        if traj == "sine":
            mv = w & (np.abs(dthf) > 0.05)
            X = np.column_stack([np.sin(th), ddth, np.sign(dthf), dthf, np.ones_like(th)])[mv]
            row = dict(info)
            for name, y in (("sensor", tau_meas), ("effort", d["effort"]), ("cmd", d["tau_motor"])):
                beta, *_ = np.linalg.lstsq(X, lp(y)[mv], rcond=None)
                res = lp(y)[mv] - X @ beta
                for k, v in zip(("K", "I", "Fc", "b", "c0"), beta):
                    row[f"{name}_{k}"] = float(v)
                row[f"{name}_res_rms"] = rms(res)
            reg.append(row)
            cm = lp(d["tau_motor"] - tau_meas)
            for sgn in (1, -1):
                for lo, hi in zip(BINS[:-1], BINS[1:]):
                    k = w & (sgn * dthf >= lo) & (sgn * dthf < hi)
                    if k.sum() < 20:
                        continue
                    vc = sgn * 0.5 * (lo + hi)
                    fb.append({**info, "sign": sgn, "v_lo": lo, "v_hi": hi, "n": int(k.sum()),
                               "cmd_minus_meas": float(np.mean(cm[k])),
                               "F_hat_mean": float(np.mean(friction(dthf[k], p["friction"]))),
                               "F_hat_center": float(friction(np.array([vc]), p["friction"])[0])})

        if ctrl in ("C3", "C4"):
            ref_M = lp(tau_meas - G) - M * ddth
            ref_I = lp(tau_meas - G) - I1 * ddth
            est = d["tau_hat_d"] if ctrl == "C3" else d["tau_ctrl"] - d["mu_v0"]
            row = dict(info)
            ef = lp(est)
            row["est_rmse_M"] = rms((ef - ref_M)[w])
            row["est_rmse_I1"] = rms((ef - ref_I)[w])
            if ctrl == "C4":
                efc = lp(est - M * ddth)
                row["estcorr_rmse_M"] = rms((efc - ref_M)[w])
                row["estcorr_rmse_I1"] = rms((efc - ref_I)[w])
            if ctrl == "C3":
                for s in (0.8, 1.2):
                    q = copy.deepcopy(p)
                    q["friction"]["scale"] = s
                    e2 = lp(replay_ndob(q, d, dt))
                    row[f"est_rmse_F{s}"] = rms((e2 - ref_M)[w])
                    row[f"est_shift_F{s}"] = float(np.mean((e2 - ef)[w]))
            sens.append(row)
        print(f"\r{n} trials", end="", flush=True)
    print()
    pd.DataFrame(reg).to_csv(OUT / "E1_regression.csv", index=False)
    pd.DataFrame(fb).to_csv(OUT / "E1_friction_bins.csv", index=False)
    pd.DataFrame(sens).to_csv(OUT / "E1_sensitivity.csv", index=False)
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
