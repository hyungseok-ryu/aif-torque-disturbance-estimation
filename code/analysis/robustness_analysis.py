#!/usr/bin/env python3
"""Robustness margins of the three controllers in the validated linear model (analysis code, outside the code hash;
added 2026-12-08, exploratory: not in plan section 7).

  cd code/analysis && python3 robustness_analysis.py
  -> data_r1/analysis/results/lin_margins.csv
     data_r1/analysis/results/lin_front_L1.csv   accuracy-noise front of the two families in the model

Same construction as linear_analysis.closed_loop_op (identified plant per load, rig timing, controller replicas of
linmodel.py linearized at theta0), extended by
- n extra ticks of input delay (2 ms each) between the controller output and the plant -> delay margin in ticks
  (largest n that keeps all eigenvalues inside the unit circle);
- a scale k on the plant input (torque constant / actuator gain error) -> stable interval [k_lo, k_hi] around 1;
- continuous delay margin from the loop frequency response broken at the plant input, min over gain crossovers
  of PM / w_c (checks the tick result and resolves it below one tick);
- noise: stationary rms of the torque and of the position error for velocity noise sigma_v = 0.05 rad/s
  (rest noise on the rig 0.054), from the discrete Lyapunov equation.
Front (L1 plant, theta0 = 0): sine 0.1 rad / 8 s simulated with friction off (as lin_sine.csv, which reproduces
the rig RMSE), RMSE per rad of amplitude, against the noise torque for sigma_v = 0.05, over C3 X_inv 0.05-2.5 and
C4 kappa_a 0.05-0.4 and pi_v0 e^3 / e^5 (the E2 / E3 axes). C1 = C3 with X_inv = 0 is the floor of the NDOB family.
Settings: the E1 values (C3 X_inv 1.0, C4 kappa_a 0.2) and the matched-smoothness pair of the trade-off
(07 section 6: C3 X_inv 0.5 and C4 kappa_a 0.4 have the same high-frequency torque on the rig, 0.114 / 0.125).
"""
import copy
import math

import numpy as np
import pandas as pd
import yaml
from scipy.linalg import solve_discrete_lyapunov

from linear_analysis import AGE, AIF, OUT, ROOT, T, ctrl_jacobians, lm

SIGMA_V = 0.05


def closed_loop_ext(p, pl, name, th0, n_extra=0, k=1.0, jac=None):
    """closed_loop_op with n_extra ticks of input delay and plant input scale k.
    State: [x_k, x_{k-1}, u_{k-1}, ..., u_{k-3-n}, c_k]. jac = (Acc, Acy, Kuc, Kuy, nc) overrides the controller
    linearization (used by filtered_pid_check.py for controllers that are not in linmodel.CTRL)."""
    D = pl["D"]
    delta = D - T
    A, B = lm.plant_matrices(pl, kg_scale=math.cos(th0))
    B = B * k
    P1, g1 = lm.flow(A, B, T - delta)
    Pd, gd = lm.flow(A, B, delta)
    Phi, G2, G1 = P1 @ Pd, P1 @ gd, g1
    Pm, gm = lm.flow(A, B, T - AGE)
    Cy = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])
    Ky_x, Ky_u = Cy @ Pm, Cy @ gm
    Acc, Acy, Kuc, Kuy, nc = jac if jac is not None else ctrl_jacobians(p, name, th0)
    nu = 3 + n_extra                      # u_{k-1} ... u_{k-nu}
    ix, ixp, iu, ic = 0, 4, 8, 8 + nu
    N = ic + nc
    Y = np.zeros((2, N))
    Y[:, ixp:ixp + 4] = Ky_x
    Y[:, iu + nu - 1] = Ky_u              # measurement sees u_{k-3-n}
    U = Kuy @ Y
    U[ic:ic + nc] += Kuc
    Acl = np.zeros((N, N))
    Acl[ix:ix + 4, ix:ix + 4] = Phi
    Acl[ix:ix + 4, iu + n_extra + 1] += G2   # plant gets u_{k-2-n} over the first delta
    Acl[ix:ix + 4, iu + n_extra] += G1       # and u_{k-1-n} over the rest
    Acl[ixp:ixp + 4, ix:ix + 4] = np.eye(4)
    Acl[iu, :] = U
    for j in range(1, nu):
        Acl[iu + j, iu + j - 1] = 1.0
    Acl[ic:ic + nc, :] = Acy @ Y
    Acl[ic:ic + nc, ic:ic + nc] += Acc
    Bn = np.zeros(N)
    Bn[iu] = Kuy[1]
    Bn[ic:ic + nc] = Acy[:, 1]
    return Acl, Bn, U, Kuy[1]


def stable(Acl):
    return np.max(np.abs(np.linalg.eigvals(Acl))) < 1.0


def loop_delay_margin(p, pl, name, th0):
    """Loop broken at the plant input: L(w) = -H(z) P(z); delay margin = min over |L| = 1 of PM / w."""
    D = pl["D"]
    delta = D - T
    A, B = lm.plant_matrices(pl, kg_scale=math.cos(th0))
    P1, g1 = lm.flow(A, B, T - delta)
    Pd, gd = lm.flow(A, B, delta)
    Phi, G2, G1 = P1 @ Pd, P1 @ gd, g1
    Pm, gm = lm.flow(A, B, T - AGE)
    Cy = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])
    Ky_x, Ky_u = Cy @ Pm, Cy @ gm
    Acc, Acy, Kuc, Kuy, nc = ctrl_jacobians(p, name, th0)
    f = np.logspace(-2, math.log10(249.9), 20000)
    L = np.empty(len(f), complex)
    for i, fh in enumerate(f):
        z = np.exp(1j * 2 * math.pi * fh * T)
        X = np.linalg.solve(z * np.eye(4) - Phi, G2 / z + G1)      # x per u (u_{k-2}: z^-2, x_{k+1}: z)
        P = Ky_x @ X / z + Ky_u / z ** 3
        H = Kuy.astype(complex)
        if nc:
            H = H + Kuc @ np.linalg.solve(z * np.eye(nc) - Acc, Acy)
        L[i] = -(H @ P)
    mag = np.abs(L)
    idx = np.where(np.diff(np.sign(mag - 1.0)) != 0)[0]
    best = (np.inf, np.nan, np.nan)
    for i in idx:
        w = 2 * math.pi * f[i]
        pm = math.pi + np.angle(L[i])           # phase margin in rad, in (-pi, pi]
        pm = (pm + math.pi) % (2 * math.pi) - math.pi
        dm = pm / w if pm > 0 else 0.0
        if dm < best[0]:
            best = (dm, f[i], math.degrees(pm))
    return best


def gain_interval(p, pl, name, th0):
    ks = np.exp(np.linspace(math.log(0.02), math.log(50), 400))
    st = np.array([stable(closed_loop_ext(p, pl, name, th0, 0, k)[0]) for k in ks])
    i1 = np.argmin(np.abs(ks - 1.0))
    if not st[i1]:
        return np.nan, np.nan
    lo = i1
    while lo > 0 and st[lo - 1]:
        lo -= 1
    hi = i1
    while hi < len(ks) - 1 and st[hi + 1]:
        hi += 1
    return (ks[lo] if lo > 0 else 0.0), (ks[hi] if hi < len(ks) - 1 else np.inf)


def front(p0, pl):
    A_, P_ = 0.1, 8.0
    w_ = 2 * math.pi / P_
    ref = lambda k: (A_ * math.sin(w_ * k * T), A_ * w_ * math.cos(w_ * k * T), -A_ * w_ ** 2 * math.sin(w_ * k * T))
    n = int(4 * P_ / T)
    t = np.arange(n) * T + T
    ev = (t >= 16) & (t < 32)
    grid = [("C1", {}, "C1")] \
        + [("C3", {"ndob": {"X_inv": x}}, f"X_inv {x}") for x in (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.5)] \
        + [("C4", {"aif": {"kappa_a": k}}, f"kappa_a {k}") for k in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4)] \
        + [("C4", {"aif": {"log_pi_v": [v, 0.0, 0.0]}}, f"pi_v0 e^{v:g}") for v in (3.0, 5.0)]
    rows = []
    for name, ov, lab in grid:
        p = copy.deepcopy(p0)
        for sec, kv in ov.items():
            p[sec].update(kv)
        q = copy.deepcopy(p)
        q["friction"]["scale"] = 0.0
        Acl, Bn, Cu, Du = closed_loop_ext(p, pl, name, 0.0)
        W = solve_discrete_lyapunov(Acl, np.outer(Bn, Bn))
        thr, _, _ = lm.simulate(q, pl, name, ref, n, AGE)
        e = A_ * np.sin(w_ * t) - thr
        rows.append({"ctrl": name, "setting": lab, "rmse_per_rad": float(np.sqrt(np.mean(e[ev] ** 2)) / A_),
                     "noise_torque": SIGMA_V * math.sqrt(Cu @ W @ Cu + Du ** 2)})
    return pd.DataFrame(rows)


def main():
    p0 = yaml.safe_load(open(AIF / "config" / "params.yaml"))
    plants = {ld: yaml.safe_load(open(ROOT / "analysis" / f"plant_{ld}.yaml")) for ld in ("L0", "L1", "L2")}
    settings = [("C1", "E1", {}), ("C3", "E1 (X_inv 1.0)", {}), ("C4", "E1 (kappa_a 0.2)", {}),
                ("C3", "matched (X_inv 0.5)", {"ndob": {"X_inv": 0.5}}),
                ("C4", "matched (kappa_a 0.4)", {"aif": {"kappa_a": 0.4}})]
    rows = []
    for ld, pl in plants.items():
        for th0 in (0.0, 1.0):
            for name, label, ov in settings:
                p = copy.deepcopy(p0)
                for sec, kv in ov.items():
                    p[sec].update(kv)
                Acl, Bn, Cu, Du = closed_loop_ext(p, pl, name, th0)
                ok = stable(Acl)
                n = 0
                while n < 200 and stable(closed_loop_ext(p, pl, name, th0, n + 1)[0]):
                    n += 1
                dm, fc, pm = loop_delay_margin(p, pl, name, th0)
                klo, khi = gain_interval(p, pl, name, th0)
                tn = en = np.nan
                if ok:
                    W = solve_discrete_lyapunov(Acl, np.outer(Bn, Bn))
                    tn = SIGMA_V * math.sqrt(Cu @ W @ Cu + Du ** 2)
                    en = SIGMA_V * math.sqrt(W[0, 0])        # plant motor-side angle x[0]
                rows.append({"load": ld, "theta0": th0, "ctrl": name, "setting": label, "stable": ok,
                             "extra_delay_ticks_stable": n, "delay_margin_ms_loop": dm * 1e3,
                             "crossover_hz": fc, "phase_margin_deg": pm, "gain_k_lo": klo, "gain_k_hi": khi,
                             "noise_torque": tn, "noise_angle": en})
                print(rows[-1])
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "lin_margins.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.to_string(float_format=lambda x: f"{x:.4g}"))
    fr = front(p0, plants["L1"])
    fr.to_csv(OUT / "lin_front_L1.csv", index=False)
    print(fr.to_string(float_format=lambda x: f"{x:.4g}"))


if __name__ == "__main__":
    main()
