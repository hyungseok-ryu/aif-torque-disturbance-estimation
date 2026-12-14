#!/usr/bin/env python3
"""Would a velocity filter give the NDOB (= PID) the smoothness of the AIF? (analysis code, outside the code hash;
added 2026-12-08, exploratory, model only)

  cd code/analysis && python3 filtered_pid_check.py
  -> data_r1/analysis/results/lin_front_filtered_L1.csv

The comparison in the experiments uses raw encoder velocity in every controller (manuscript design, plan 2026-11-29).
The obvious objection to "AIF covers a low-vibration region the NDOB family cannot reach" is that a PID/NDOB is
normally run with a filtered velocity. Here C1 and C3 get a first-order filter on the measured velocity
(w_f <- w_f + alpha (theta' - w_f), alpha = 1 - exp(-2 pi f_c T), the current sample included, used in the PD term
and in the NDOB p = X_inv w_f) and are placed on the same accuracy-noise plane as the AIF (lin_front_L1.csv):
L1 plant, theta0 = 0, sine 0.1 rad / 8 s with friction off (RMSE per rad), noise torque for sigma_v = 0.05 rad/s,
and the weakest closed-loop mode above 5 Hz and the overshoot / t95 of a 0.1 rad step (friction off) - the common
spec of 06_parameter_selection.md: HF damping >= 0.2, overshoot <= 5 %.
"""
import copy
import math

import numpy as np
import pandas as pd
import yaml
from scipy.linalg import solve_discrete_lyapunov

from linear_analysis import AGE, AIF, OUT, ROOT, T, lm
from robustness_analysis import SIGMA_V, closed_loop_ext


class Filtered:
    def __init__(self, inner, fc):
        self.inner = inner
        self.n = inner.n + 1
        self.al = 1.0 - math.exp(-2 * math.pi * fc * T)

    def step(self, c, y, r):
        wf = c[-1] + self.al * (y[1] - c[-1])
        cn, u = self.inner.step(c[:-1], (y[0], wf), r)
        return np.concatenate([cn, [wf]]), u


def jacobians(ctrl):
    nc = ctrl.n
    c0, y0, r0 = np.zeros(nc), np.zeros(2), (0.0, 0.0, 0.0)

    def f(c, y):
        cn, u = ctrl.step(c, y, r0)
        return np.concatenate([cn, [u]])

    eps = 1e-7
    Jc, Jy = np.zeros((nc + 1, nc)), np.zeros((nc + 1, 2))
    for i in range(nc):
        e = np.zeros(nc); e[i] = eps
        Jc[:, i] = (f(c0 + e, y0) - f(c0 - e, y0)) / (2 * eps)
    for i in range(2):
        e = np.zeros(2); e[i] = eps
        Jy[:, i] = (f(c0, y0 + e) - f(c0, y0 - e)) / (2 * eps)
    return Jc[:nc], Jy[:nc], Jc[nc], Jy[nc], nc


def evaluate(p, pl, base, fc, label):
    if base == "C4":   # AIF: its own linearization and initial state (simulate handles "C4")
        from linear_analysis import ctrl_jacobians
        jac, sim_name = ctrl_jacobians(p, "C4", 0.0), "C4"
    else:
        make = (lambda q: Filtered(lm.CTRL[base](q), fc)) if fc else (lambda q: lm.CTRL[base](q))
        lm.CTRL["F"] = make
        jac, sim_name = jacobians(make(p)), "F"
    Acl, Bn, Cu, Du = closed_loop_ext(p, pl, "F", 0.0, jac=jac)
    ms = lm.modes(Acl)
    rho = max(m[0] for m in ms)
    hf = [m for m in ms if m[1] > 5.0 and m[3].imag >= 0]
    wk = min(hf, key=lambda m: m[2]) if hf else (0, np.nan, np.nan, 0)
    row = {"ctrl": base, "setting": label, "f_c_hz": fc or np.inf, "stable": rho < 1,
           "weakest_hf_hz": wk[1], "weakest_hf_damping": wk[2], "rmse_per_rad": np.nan, "noise_torque": np.nan}
    if rho < 1:
        W = solve_discrete_lyapunov(Acl, np.outer(Bn, Bn))
        row["noise_torque"] = SIGMA_V * math.sqrt(Cu @ W @ Cu + Du ** 2)
        q = copy.deepcopy(p)
        q["friction"]["scale"] = 0.0
        A_, P_ = 0.1, 8.0
        w_ = 2 * math.pi / P_
        ref = lambda k: (A_ * math.sin(w_ * k * T), A_ * w_ * math.cos(w_ * k * T), -A_ * w_ ** 2 * math.sin(w_ * k * T))
        n = int(4 * P_ / T)
        t = np.arange(n) * T + T
        ev = (t >= 16) & (t < 32)
        thr, _, _ = lm.simulate(q, pl, sim_name, ref, n, AGE)
        e = A_ * np.sin(w_ * t) - thr
        row["rmse_per_rad"] = float(np.sqrt(np.mean(e[ev] ** 2)) / A_)
        k0 = int(0.5 / T)
        step = lambda k: (0.1 if k >= k0 else 0.0, 0.0, 0.0)
        ths, _, _ = lm.simulate(q, pl, sim_name, step, k0 + int(2.0 / T), AGE)
        row["step_overshoot_pct"], row["step_t95"] = lm.step_metrics(ths, 0.1, k0)
    return row


def main():
    p0 = yaml.safe_load(open(AIF / "config" / "params.yaml"))
    pl = yaml.safe_load(open(ROOT / "analysis" / "plant_L1.yaml"))
    rows = []
    for name in ("C4",):   # AIF E1 setting, same step test, for reference
        rows.append(evaluate(p0, pl, name, None, "AIF E1 (kappa_a 0.2)"))
    for fc in (None, 40.0, 20.0, 10.0, 5.0):
        rows.append(evaluate(p0, pl, "C1", fc, f"C1 f_c {fc}"))
        for x in (0.25, 0.5, 1.0, 1.5, 2.5):
            p = copy.deepcopy(p0)
            p["ndob"]["X_inv"] = x
            rows.append(evaluate(p, pl, "C3", fc, f"X_inv {x} f_c {fc}"))
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df["meets_hf_damping_spec"] = (df.weakest_hf_damping >= 0.2) & (df.step_overshoot_pct <= 5.0)
    # NDOB noise torque at the accuracy of each AIF setting (log interpolation along each filtered NDOB curve)
    aif = pd.read_csv(OUT / "lin_front_L1.csv")
    aif = aif[aif.ctrl == "C4"]
    cmp = []
    for _, a in aif.iterrows():
        r = {"aif_setting": a.setting, "aif_rmse": a.rmse_per_rad, "aif_noise": a.noise_torque}
        for fc, g in df[(df.ctrl == "C3") & df.stable & df.meets_hf_damping_spec.astype(bool)].groupby("f_c_hz"):
            g = g.sort_values("rmse_per_rad")
            if len(g) >= 2 and g.rmse_per_rad.min() <= a.rmse_per_rad <= g.rmse_per_rad.max():
                r[f"ndob_noise_fc{fc:g}"] = float(np.exp(np.interp(np.log(a.rmse_per_rad), np.log(g.rmse_per_rad),
                                                                   np.log(g.noise_torque))))
        cmp.append(r)
    out = pd.concat([df, pd.DataFrame(cmp)], ignore_index=True)
    out.to_csv(OUT / "lin_front_filtered_L1.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(df.to_string(float_format=lambda v: f"{v:.4g}"))
    print(pd.DataFrame(cmp).to_string(float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
