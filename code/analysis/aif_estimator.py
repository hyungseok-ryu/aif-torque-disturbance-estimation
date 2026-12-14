#!/usr/bin/env python3
"""Feasibility test (2026-12-08, exploratory, offline; analysis code outside the code hash):
an active-inference disturbance estimator whose generative model contains the applied torque, with the
disturbance as an inferred hidden state and the payload / friction parameters learned by free-energy descent.

  cd code/analysis && python3 aif_estimator.py
  -> data_r1/analysis/results/AE_train.csv   hyper-parameter selection on the pre-check trials
     data_r1/analysis/results/AE_test.csv    per E1 / E4 trial: learned parameters, R3 RMSE, noise

Why: in the controller's generative model the action does not appear (R3-5), so a - mu_v carries M_hat theta''
(Eq. 24) and model parameters cancel (07 section 14.9: no learning signal). Here the action is an input of the
generative model. Two levels, both gradient descents on one Laplace free energy:

 level 1 (states, every tick T = 2 ms)
   prediction  w- = mu_w + T [a_(k-1-delta) - G0 sin(theta) - F_hat(mu_w) - mu_d] / M_hat   (D operator + dynamics)
   sensory     theta measured with precision -> mu_theta = theta (pi_s0 is effectively infinite; 07 14.9)
   velocity    mu_w = w- + K_w (w_meas - w-),  K_w = pi_s1 / (pi_s1 + pi_w)
   disturbance mu_d <- mu_d - beta_d M_hat (w_meas - w-)      (gradient of the velocity prediction error w.r.t. d;
               beta_d = disturbance inference rate [1/s])
   mu_d is the lumped disturbance in the manuscript convention tau_d = tau - M theta'' - G - F.
 level 2 (parameters, empirical prior of the disturbance): mu_d ~ N(m, 1/pi_d), m = dg sin(theta) + df F_hat(mu_w)
   dg = payload gravity coefficient [N m], df = friction-scale error (actual = (1 + df) F_hat);
   variational-Laplace (natural-gradient) update with a running curvature R = <x x^T>, time constant tau_p:
   phi <- phi + (T / tau_p) R^-1 x (mu_d - m),   x = [sin(theta), F_hat(mu_w)].
Hyper-parameters (K_w, beta_d, delta) are chosen on the PRE-CHECK trials only (data_r1/precheck, L0/L1, never
used in the paper's statistics) by the free-energy / prediction-error criterion: mean squared velocity prediction
error w_meas - w-. tau_p is fixed a priori to one reference period (8 s) and varied (2, 4, 16 s) as sensitivity.
Evaluation on the E1 and E4 trials only. Ground truth for the parameters is independent of the estimator:
link-side gravity coefficient from the torque-sensor regression (E1_regression.csv sensor_K) and the actuator
friction ratio from the command - sensor bins (07 section 9.1, about 0.8).
"""
import itertools
import math

import numpy as np
import pandas as pd

from analyze_all import NAME, OUT, ROOT, friction, hp, load, lp, rms, windows

PRE = ROOT / "precheck"


def run(p, d, Kw, beta_d, delta, tau_p, learn=True):
    """Vectorized over configurations (1-D arrays of equal length). Returns per-tick arrays (n, nc)."""
    T = 1.0 / p["rig"]["control_hz"]
    m = p["model"]
    M = m["m1"] * m["L"] ** 2 / 3
    G0 = m["m1"] * m["g"] * m["c"]
    fr = p["friction"]
    th, w, a = d["theta"], d["dtheta"], d["tau_ctrl"]
    sth = np.sin(th)
    n = len(th)
    Kw, beta_d = np.asarray(Kw, float), np.asarray(beta_d, float)
    delta, lam = np.asarray(delta, int), T / np.asarray(tau_p, float)
    nc = len(Kw)
    mu_w = np.full(nc, w[0])
    mu_d = np.full(nc, float(np.mean(a[:50]) - G0 * sth[0]))     # start at the rest residual
    p0, p1 = np.zeros(nc), np.zeros(nc)                          # dg, df
    r00, r01, r11 = (np.full(nc, 1e-2), np.zeros(nc), np.full(nc, 1e-2))
    out = {k: np.empty((n, nc)) for k in ("mu_d", "mu_w", "innov", "dg", "df")}
    innov = np.zeros(nc)
    for k in range(n):
        if k > 0:
            ia = np.maximum(k - 1 - delta, 0)
            w_pred = mu_w + T * (a[ia] - G0 * sth[k - 1] - friction(mu_w, fr) - mu_d) / M
            innov = w[k] - w_pred
            mu_w = w_pred + Kw * innov
            mu_d = mu_d - beta_d * M * innov
            if learn:
                x0, x1 = sth[k], friction(mu_w, fr)
                r00 += lam * (x0 * x0 - r00)
                r01 += lam * (x0 * x1 - r01)
                r11 += lam * (x1 * x1 - r11)
                err = mu_d - p0 * x0 - p1 * x1
                a00, a11 = r00 + 1e-4, r11 + 1e-4
                det = a00 * a11 - r01 * r01
                g0, g1 = x0 * err, x1 * err
                p0 = p0 + lam * (a11 * g0 - r01 * g1) / det
                p1 = p1 + lam * (-r01 * g0 + a00 * g1) / det
        out["mu_d"][k], out["mu_w"][k], out["innov"][k] = mu_d, mu_w, innov
        out["dg"][k], out["df"][k] = p0, p1
    return out


def train():
    grid = list(itertools.product((0.02, 0.05, 0.1, 0.2, 0.4, 0.8), (5, 10, 20, 40, 80, 160), (0, 1)))
    Kw, bd, dl = map(np.array, zip(*grid))
    acc = np.zeros(len(grid))
    n_tr = 0
    for f in sorted(PRE.glob("2026*/E*")):
        mm = NAME.match(f.name)
        if not mm or mm.group(3) not in ("C1", "C3", "C4"):
            continue
        p, meta, d = load(f)
        o = run(p, d, Kw, bd, dl, np.full(len(Kw), 8.0), learn=False)
        k = d["t"] >= 1.0
        acc += np.mean(o["innov"][k] ** 2, axis=0)
        n_tr += 1
        print(f"\rtrain {n_tr}", end="", flush=True)
    print()
    tr = pd.DataFrame({"K_w": Kw, "beta_d": bd, "delta": dl, "mse_innov": acc / n_tr}).sort_values("mse_innov")
    tr.to_csv(OUT / "AE_train.csv", index=False)
    return tr, n_tr


def test(best, taus=(8.0, 2.0, 4.0, 16.0)):
    rows = []
    for f in sorted(ROOT.glob("2026*/E[14]_*")):
        mm = NAME.match(f.name)
        if not mm:
            continue
        exp, ld, ctrl, var, traj, rep = mm.groups()
        if ctrl not in ("C1", "C3", "C4") or var:
            continue
        p, meta, d = load(f)
        t, th = d["t"], d["theta"]
        m = p["model"]
        M = m["m1"] * m["L"] ** 2 / 3
        w = (t >= 5.0) & (t < 25.0) if traj == "hold" else windows(p, t, traj)
        ddth = np.gradient(lp(d["dtheta"]), t)
        r3 = lp(d["tau_ctrl"] - m["m1"] * m["g"] * m["c"] * np.sin(th)) - M * ddth
        nt = len(taus)
        oo = run(p, d, [best.K_w] * nt, [best.beta_d] * nt, [int(best.delta)] * nt, list(taus))
        o = {tp: {k: v[:, i] for k, v in oo.items()} for i, tp in enumerate(taus)}
        b = o[taus[0]]
        est = b["mu_d"] + friction(b["mu_w"], p["friction"])          # friction-neutral, as R3
        last = t >= t[-1] - 8.0
        row = {"trial": f.name, "exp": exp, "load": ld, "run": ctrl, "traj": traj, "rep": int(rep),
               "rmse_AE": rms((lp(est) - r3)[w]), "hf_AE": float(np.std(hp(est)[w]))}
        for tp in taus:
            row[f"dg_tau{tp:g}"] = float(np.mean(o[tp]["dg"][last]))
            row[f"fs_tau{tp:g}"] = 1.0 + float(np.mean(o[tp]["df"][last]))
        # decomposition: payload part, friction part, remainder (on the evaluation window)
        mdl = b["dg"] * np.sin(th) + b["df"] * friction(b["mu_w"], p["friction"])
        row["rms_mu_d"] = rms(lp(b["mu_d"])[w])
        row["rms_remainder"] = rms(lp(b["mu_d"] - mdl)[w])
        rows.append(row)
        print(f"\rtest {len(rows)}", end="", flush=True)
    print()
    return pd.DataFrame(rows)


def main():
    tr, n_tr = train()
    print(f"pre-check trials used: {n_tr}")
    print(tr.head(8).to_string(index=False))
    best = tr.iloc[0]
    te = test(best)
    te.to_csv(OUT / "AE_test.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    G0ref = pd.read_csv(OUT / "E1_regression.csv").groupby("load")["sensor_K"].mean()
    s = te[te.traj == "sine"].groupby(["load", "run"])[[c for c in te.columns if c.startswith(("dg_", "fs_"))]].mean()
    print(s.round(4))
    print("sensor regression K (total link gravity coefficient):", G0ref.round(4).to_dict(), " nominal G0 1.032 ->",
          {k: round(v - 1.0322, 4) for k, v in G0ref.items()}, "payload part")
    ee = pd.read_csv(OUT / "E_estimators.csv")
    mg = te.merge(ee[["trial", "rmse_N", "rmse_A", "rmse_Ac", "rmse_ID80", "hf_N", "hf_A", "hf_Ac"]], on="trial")
    print(mg.groupby(["exp", "traj", "load", "run"])[["rmse_AE", "rmse_N", "rmse_A", "rmse_Ac", "rmse_ID80",
                                                     "hf_AE", "hf_N", "hf_A", "rms_mu_d", "rms_remainder"]]
          .mean().round(4).to_string())


if __name__ == "__main__":
    main()
