#!/usr/bin/env python3
"""Disturbance-estimator variants on the E1 and E4 trials (analysis code, outside the code hash; added 2026-12-08).

  cd code/analysis && python3 analyze_estimation.py
  -> data_r1/analysis/results/E_estimators.csv          one row per trial (C1, C3, C4 runs of E1 and E4)
     data_r1/analysis/results/E_estimators_summary.csv  means per cell and paired comparisons (paired t, Holm)

Why (07_results_analysis.md section 7.4): Eq. (24) shows that the AIF estimate a - mu_v contains the nominal
inertial torque M_hat theta'' because mu_x'' stays near zero (s'' has zero precision). This script asks two
questions on the existing logs, without new experiments (the AIF estimate is a read-out that the action does not
use, and the belief replay equals the log to 2e-7, so a read-out computed here is exactly what an online read-out
would have produced):
 (1) Does a causal correction of the inertial term, using only the AIF's own belief, make the estimate accurate?
     Ac = a - mu_v - M_hat D[mu_x'], D = backward difference of the velocity belief (its motion, which in
     generalized coordinates mu_x'' should equal). No new parameter.
 (2) Is what remains specific to AIF? Control: a plain causal inverse-dynamics residual of the command,
     ID_l = tau_ctrl - G_hat(theta) - M_hat D[LPF1_l theta'], no observer and no belief, with
     l = kappa_x pi_s1 = 80.7 1/s (the bandwidth at which mu_x' follows theta') and l = beta = X_inv/M_hat = 25 1/s
     (the NDOB observer pole).
All estimates are compared in the friction-neutral convention R3 of analyze_all.py (each estimate plus its own
friction term; ID needs none, it is already the full residual), after the one 6 Hz zero-phase filter.
Because that filter removes the estimates' own high-frequency noise, the noise above 10 Hz of the raw estimate
(hf_*) is reported next to every RMSE: accuracy after filtering and raw noise are the two axes of the trade-off.
NDOB = LPF_beta of the exact residual (derivation in section 7.4), i.e. command and acceleration are lagged alike.
"""
import math

import numpy as np
import pandas as pd
from scipy import stats

from analyze_all import NAME, OUT, ROOT, friction, holm, hp, load, lp, replay_aif_belief, replay_ndob, rms, windows

ESTS = ("N", "A", "Ac", "Acorr", "ID80", "ID25")


def lpf1_deriv(x, lam, dt):
    """Causal: first-order low-pass (forward Euler, value at k uses data up to k-1), then backward difference."""
    y = np.empty_like(x)
    a = float(x[0])
    for k in range(len(x)):
        y[k] = a
        a += dt * lam * (x[k] - a)
    return np.concatenate([[0.0], np.diff(y) / dt])


def t63(t, x, thr=0.63):
    b = (t >= 4.0) & (t < 5.0)
    k = (t >= 5.0) & (t < 10.0)
    reach = np.where((x - np.mean(x[b]))[k] <= -thr)[0]
    return float(t[k][reach[0]] - 5.0) if len(reach) else np.nan


def trial(f, info):
    p, meta, d = load(f)
    dt = 1.0 / p["rig"]["control_hz"]
    m = p["model"]
    M = m["m1"] * m["L"] ** 2 / 3
    t, th = d["t"], d["theta"]
    w = (t >= 5.0) & (t < 25.0) if info["traj"] == "hold" else windows(p, t, info["traj"])
    ddth = np.gradient(lp(d["dtheta"]), t)
    G = m["m1"] * m["g"] * m["c"] * np.sin(th)
    r3 = lp(d["tau_ctrl"] - G) - M * ddth
    estN = replay_ndob(p, d, dt)
    muv, mux1 = replay_aif_belief(p, d, dt)
    estA = d["tau_ctrl"] - muv
    FN = friction(d["dtheta_d"], p["friction"])
    FA = friction(mux1, p["friction"])
    lam = p["aif"]["kappa_x"] * math.exp(p["aif"]["log_pi_s"][1])
    beta = p["ndob"]["X_inv"] / M
    est = {"N": estN + FN, "A": estA + FA,
           "Ac": estA + FA - M * np.concatenate([[0.0], np.diff(mux1) / dt]),
           "Acorr": estA + FA - M * ddth,
           "ID80": d["tau_ctrl"] - G - M * lpf1_deriv(d["dtheta"], lam, dt),
           "ID25": d["tau_ctrl"] - G - M * lpf1_deriv(d["dtheta"], beta, dt)}
    r = dict(info, lam=lam, beta=beta, r3_rms=rms(r3[w]))
    for k, e in est.items():
        r[f"rmse_{k}"] = rms((lp(e) - r3)[w])
        r[f"hf_{k}"] = float(np.std(hp(e)[w]))
    if info["traj"] == "hold":
        r["t63_R3"] = t63(t, r3)
        for k, e in est.items():
            r[f"t63_{k}"] = t63(t, lp(e))
        r["t63_N_plain"] = t63(t, lp(estN))   # tau_hat_d alone (F(theta_d') = 0 at hold: same as N)
        r["t63_A_plain"] = t63(t, lp(estA))   # a - mu_v alone: also moves with F(mu_x') when the belief velocity moves
    return r


def main():
    rows = []
    for f in sorted(ROOT.glob("2026*/E[14]_*")):
        mm = NAME.match(f.name)
        if not mm:
            continue
        exp, ld, ctrl, var, traj, rep = mm.groups()
        if ctrl not in ("C1", "C3", "C4") or var:
            continue
        rows.append(trial(f, {"trial": f.name, "exp": exp, "load": ld, "run": ctrl, "traj": traj, "rep": int(rep)}))
        print(f"\r{len(rows)} trials", end="", flush=True)
    print()
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "E_estimators.csv", index=False)

    keys = ["exp", "traj", "load", "run"]
    summ = df.groupby(keys)[[c for c in df.columns if c.startswith(("rmse_", "hf_", "t63_"))]].mean().reset_index()
    # paired comparisons on the same runs (tracking runs C3, C4; C1 runs listed but not tested: the AIF replay
    # is unfair on a run that does not track, 07 section 7.2)
    tests = []
    for (a, b) in (("Ac", "N"), ("A", "N"), ("Ac", "ID80"), ("ID25", "N")):
        for cell, g in df[df.run.isin(["C3", "C4"])].groupby(keys):
            x, y = g[f"rmse_{a}"].to_numpy(), g[f"rmse_{b}"].to_numpy()
            tests.append(dict(zip(keys, cell), comparison=f"{a} vs {b}", n=len(x), mean_a=x.mean(), mean_b=y.mean(),
                              ratio_b_over_a=y.mean() / x.mean(), n_a_lower=int(np.sum(x < y)),
                              p_t=float(stats.ttest_rel(x, y).pvalue)))
    tdf = pd.DataFrame(tests)
    tdf["p_t_holm"] = np.nan
    for c, g in tdf.groupby("comparison"):
        tdf.loc[g.index, "p_t_holm"] = holm(g["p_t"].to_numpy())
    summ.to_csv(OUT / "E_estimators_summary.csv", index=False)
    tdf.to_csv(OUT / "E_estimators_tests.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(summ.round(4).to_string(index=False))
    print(tdf.round(5).to_string(index=False))
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
