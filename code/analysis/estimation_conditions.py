#!/usr/bin/env python3
"""Conditions under which each disturbance estimate is accurate (analysis code, outside the code hash; added
2026-12-08, exploratory, answers R4-4 "under which conditions does the AIF estimate represent the disturbance").

  cd code/analysis && python3 estimation_conditions.py
  -> data_r1/analysis/results/E_conditions_acc.csv   error by |theta''| bin (E1, same runs)
     data_r1/analysis/results/E_conditions_vel.csv   error by |theta'| bin (E1, same runs)
     data_r1/analysis/results/E4_phases.csv          E4: step phase, sine-injection phase, lag at 0.5 Hz

Same estimates and reference as analyze_estimation.py (friction-neutral R3, each estimate plus its own friction
term, 6 Hz zero-phase filter): N = NDOB, A = a - mu_v (Eq. 23), Ac = A - M_hat D[mu_x'] (causal inertial correction).
Bins: theta'' and theta' from the same 6 Hz filtered velocity as R3, evaluation windows of analyze_all.windows.
Per trial and bin: RMSE of lp(estimate) - R3 over the samples in the bin; cell value = mean over trials; count of
trials in which A (or Ac) is below N. Runs C3 and C4 (the C1 replay is unfair to the AIF: 07 section 7.2).
E4 (5-25 s): step phase 5-10 s, sine phase 15-25 s (0.5 sin(pi t) N m injected); at 0.5 Hz the complex amplitude
of each filtered estimate and of R3 over 16-24 s (four whole periods, starting one second after the onset), gain =
|est|/|R3|, lag = -phase difference / w. The window must be a whole number of periods: over 16-25 s (4.5 periods, used
until 2026-12-08) the non-zero mean of the signals leaks into the 0.5 Hz amplitude and shifts the AIF lag by up to 2 ms
(NDOB lag unchanged at 39-41 ms).
"""
import math

import numpy as np
import pandas as pd

from analyze_all import NAME, OUT, ROOT, friction, load, lp, replay_aif_belief, replay_ndob, windows

ACC_EDGES = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, np.inf]      # rad/s^2
VEL_EDGES = [0.0, 0.05, 0.1, 0.2, 0.4, 0.8, np.inf]                 # rad/s
ESTS = ("N", "A", "Ac")


def estimates(p, d):
    dt = 1.0 / p["rig"]["control_hz"]
    m, fr = p["model"], p["friction"]
    M = m["m1"] * m["L"] ** 2 / 3
    t, th = d["t"], d["theta"]
    vel = lp(d["dtheta"])
    acc = np.gradient(vel, t)
    r3 = lp(d["tau_ctrl"] - m["m1"] * m["g"] * m["c"] * np.sin(th)) - M * acc
    estN = replay_ndob(p, d, dt) + friction(d["dtheta_d"], fr)
    muv, mux1 = replay_aif_belief(p, d, dt)
    estA = d["tau_ctrl"] - muv + friction(mux1, fr)
    estAc = estA - M * np.concatenate([[0.0], np.diff(mux1) / dt])
    err = {k: lp(e) - r3 for k, e in (("N", estN), ("A", estA), ("Ac", estAc))}
    return t, vel, acc, r3, err, {"N": lp(estN), "A": lp(estA), "Ac": lp(estAc)}


def binned(x, err, w, edges):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = w & (np.abs(x) >= lo) & (np.abs(x) < hi)
        out.append({"lo": lo, "hi": hi, "n": int(k.sum()),
                    **{f"rmse_{e}": (float(np.sqrt(np.mean(err[e][k] ** 2))) if k.sum() >= 50 else np.nan)
                       for e in ESTS}})
    return out


def amp(x, t, f):
    return 2 * np.mean(x * np.exp(-2j * math.pi * f * t))


def main():
    acc_rows, vel_rows, e4_rows = [], [], []
    for f in sorted(ROOT.glob("2026*/E[14]_*")):
        mm = NAME.match(f.name)
        if not mm:
            continue
        exp, ld, ctrl, var, traj, rep = mm.groups()
        if ctrl not in ("C3", "C4") or var:
            continue
        p, meta, d = load(f)
        t, vel, acc, r3, err, filt = estimates(p, d)
        info = {"trial": f.name, "exp": exp, "load": ld, "run": ctrl, "traj": traj, "rep": int(rep)}
        if exp == "E1":
            w = windows(p, t, traj)
            acc_rows += [dict(info, **b) for b in binned(acc, err, w, ACC_EDGES)]
            vel_rows += [dict(info, **b) for b in binned(vel, err, w, VEL_EDGES)]
        else:
            r = dict(info)
            for name, (a, b) in (("step", (5.0, 10.0)), ("sine", (15.0, 25.0))):
                k = (t >= a) & (t < b)
                for e in ESTS:
                    r[f"{name}_rmse_{e}"] = float(np.sqrt(np.mean(err[e][k] ** 2)))
            k = (t >= 16.0) & (t < 24.0)        # four whole periods of the 0.5 Hz injection (see the docstring)
            ar = amp(r3[k], t[k], 0.5)
            r["r3_amp_0.5Hz"] = abs(ar)
            for e in ESTS:
                ae = amp(filt[e][k], t[k], 0.5)
                r[f"gain_{e}"] = abs(ae) / abs(ar)
                r[f"lag_ms_{e}"] = -float(np.angle(ae / ar)) / (2 * math.pi * 0.5) * 1e3
            e4_rows.append(r)
        print(f"\r{f.name:40s}", end="", flush=True)
    print()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    for rows, name, key in ((acc_rows, "E_conditions_acc.csv", "acc"), (vel_rows, "E_conditions_vel.csv", "vel")):
        df = pd.DataFrame(rows)
        df.to_csv(OUT / name, index=False)
        df["A_lt_N"] = df.rmse_A < df.rmse_N
        df["Ac_lt_N"] = df.rmse_Ac < df.rmse_N
        g = df.groupby(["traj", "run", "lo"])
        s = g[["n", "rmse_N", "rmse_A", "rmse_Ac"]].mean().join(g[["A_lt_N", "Ac_lt_N"]].sum()).join(
            g["rmse_N"].count().rename("trials"))
        print(f"--- by |{key}| (mean over trials; loads pooled)")
        print(s.round(4).to_string())
    e4 = pd.DataFrame(e4_rows)
    e4.to_csv(OUT / "E4_phases.csv", index=False)
    print(e4.groupby("run").mean(numeric_only=True).round(4).T.to_string())


if __name__ == "__main__":
    main()
