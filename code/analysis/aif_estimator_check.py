#!/usr/bin/env python3
"""Feasibility test, part 3 (2026-12-08, exploratory, offline; outside the code hash): is what aif_estimator_h.py
shows specific to active inference?

  cd code/analysis && python3 aif_estimator_check.py    (needs AEH_calib.csv)
  -> data_r1/analysis/results/AEH_check.csv

(1) Learning: the same natural-gradient / RLS update (tau_p = 8 s) applied to the deployed NDOB estimate tau_hat_d
    with x = [sin(theta), F_hat(theta_d')]: the classical adaptive-observer counterpart of the AIF parameter learning;
    and with the friction regressor at the measured velocity, F_hat(theta') (tau_hat_d re-referenced to it).
(2) Accuracy at matched bandwidth: the hierarchical AIF estimator with beta_d = beta of the NDOB (25 1/s), K_w and
    delta as selected (0.95, 1), phi frozen at the calibration value (prior mode), against NDOB + the same model.
    Also K_w = 1, plain (no model): should reproduce the NDOB up to the friction velocity and delta.
Trials: E1 r02-r10, all loads, C3 and C4 runs, sine and step.
"""
import numpy as np
import pandas as pd

from aif_estimator_h import TAU_P, lpf_ndob, run, trials
from analyze_all import OUT, ROOT, friction, hp, load, lp, replay_ndob, rms, windows


def rls(y, X, tau_p, dt):
    lam = dt / tau_p
    phi = np.zeros(2)
    R = np.eye(2) * 1e-2
    P = np.empty((len(y), 2))
    for k in range(len(y)):
        x = X[k]
        R += lam * (np.outer(x, x) - R)
        phi = phi + lam * np.linalg.solve(R + 1e-4 * np.eye(2), x * (y[k] - x @ phi))
        P[k] = phi
    return P


def main():
    cal = pd.read_csv(OUT / "AEH_calib.csv")
    prior = cal[(cal.source == "E1 r01") & (cal.run == "C3")].set_index("load")[["phi_g", "phi_f"]]
    rows = []
    for f, info in trials(ROOT, ("E1",)):
        if info["rep"] == 1 or info["run"] == "C1":
            continue
        p, meta, d = load(f)
        dt = 1.0 / p["rig"]["control_hz"]
        t, th = d["t"], d["theta"]
        m, fr = p["model"], p["friction"]
        M = m["m1"] * m["L"] ** 2 / 3
        beta = p["ndob"]["X_inv"] / M
        w = windows(p, t, info["traj"])
        r3 = lp(d["tau_ctrl"] - m["m1"] * m["g"] * m["c"] * np.sin(th)) - M * np.gradient(lp(d["dtheta"]), t)
        ph = prior.loc[info["load"]].to_numpy()
        FN = friction(d["dtheta_d"], fr)
        estN = replay_ndob(p, d, dt)
        r = dict(info)
        if info["traj"] == "sine":
            P = rls(estN, np.stack([np.sin(th), FN], axis=1), TAU_P, dt)
            last = t >= t[-1] - 8.0
            r["phi_g_rlsN"], r["phi_f_rlsN"] = P[last, 0].mean(), P[last, 1].mean()
            # same, with the friction regressor at the measured velocity (as the AIF uses its belief velocity)
            y = estN + FN - friction(d["dtheta"], fr)
            P = rls(y, np.stack([np.sin(th), friction(d["dtheta"], fr)], axis=1), TAU_P, dt)
            r["phi_g_rlsNmeas"], r["phi_f_rlsNmeas"] = P[last, 0].mean(), P[last, 1].mean()
        o = run(p, d, [0.95, 1.0], [beta, beta], [1, 1], [TAU_P, TAU_P], phi0=ph, learn=False, structured=True)
        o0 = run(p, d, [1.0], [beta], [1], [TAU_P], learn=False, structured=False)
        mN = ph[0] * np.sin(th) + ph[1] * FN
        est = {"prior25": o["mu_d"][:, 0] + friction(o["mu_w"][:, 0], fr),
               "prior25_K1": o["mu_d"][:, 1] + friction(o["mu_w"][:, 1], fr),
               "plain25_K1": o0["mu_d"][:, 0] + friction(o0["mu_w"][:, 0], fr),
               "N": estN + FN,
               "N+model": estN + mN - lpf_ndob(mN, beta, dt) + FN}
        for k, e in est.items():
            r[f"rmse_{k}"] = rms((lp(e) - r3)[w])
            r[f"hf_{k}"] = float(np.std(hp(e)[w]))
        rows.append(r)
        print(f"\r{len(rows)}", end="", flush=True)
    print()
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "AEH_check.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    ks = ["prior25", "prior25_K1", "plain25_K1", "N", "N+model"]
    g = df.groupby(["traj", "load", "run"])
    print(g[[f"rmse_{k}" for k in ks]].mean().round(4).to_string())
    print(g[[f"hf_{k}" for k in ks]].mean().round(4).to_string())
    s = df[df.traj == "sine"]
    print(s.groupby("load")[["phi_g_rlsN", "phi_f_rlsN", "phi_g_rlsNmeas", "phi_f_rlsNmeas"]].agg(["mean", "std"]).round(4))


if __name__ == "__main__":
    main()
