#!/usr/bin/env python3
"""Linearization analysis of plan section 7 (T12): local stability at the operating points and the
equivalent controllers (analysis code, outside the code hash; uses code/aif_exp/tools/linmodel.py unchanged).

  python3 code/analysis/linear_analysis.py
  -> data_r1/analysis/results/lin_modes.csv         closed-loop modes per load x operating point x controller
     data_r1/analysis/results/lin_equiv.csv         equivalent-controller gains at chosen frequencies
     data_r1/analysis/results/fig7_equiv_controllers.png

Model: identified two-mass plant + delay per load (data_r1/analysis/plant_L*.yaml), rig timing (measurement age
1.56 ms, command delay D, zero-order hold), controllers = the replicas of the C++ update equations in linmodel.py,
linearized numerically. linmodel.closed_loop linearizes at theta = 0 only; closed_loop_op below is the same
construction at an operating point theta0 (plant gravity stiffness k_g cos(theta0); controller state at its
equilibrium: C3 z = 0 (z enters linearly), C4 mu_x = [theta0, 0, 0], mu_v = [G(theta0), 0, 0], a = G(theta0)
(a enters linearly)). Friction: the ramp has zero slope at rest, as in linmodel.

Equivalent controllers (controller alone, plant-independent): with y = [theta, theta'] the controller is
c+ = Acc c + Acy y, u = Kuc c + Kuy y, so U(z) = H(z) Y(z), H(z) = Kuc (zI - Acc)^-1 Acy + Kuy.
- position error -> torque: K_e(w) = -H(z) [1, jw]^T  (the driver velocity is the derivative of the position)
- velocity measurement noise -> torque: H_v(w) = H(z) [0, 1]^T
C3 is algebraically a PID: substituting tau into (11) gives z+ = z + T l (N - base), a pure sum, so
tau = base - X^-1 theta' + X^-1 T sum_(j<k) (theta_d'' + K_p e + K_d e')_j, i.e. (with T sum e' ~ e)
P = M K_p + X^-1 K_d, D = M K_d + X^-1, I = X^-1 K_p; the exact discrete form is checked against K_e below.
Sine tracking in the linear model: the same plant, controllers with friction compensation off (the plant has
only its equivalent viscous damping), 0.1 rad sine of period 8 s (linear range), cycles 3-4; the error is
regressed on the reference velocity (an effective lag) and position (a gain error).
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.linalg import solve_discrete_lyapunov

AIF = (Path(__file__).resolve().parents[2] / "code/aif_exp")
sys.path.insert(0, str(AIF / "tools"))
import linmodel as lm  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = (Path(__file__).resolve().parents[2] / "data_r1")
OUT = ROOT / "analysis" / "results"
T = lm.T
AGE = 1.56e-3
SIGMA_V = 0.05


def ctrl_jacobians(p, name, th0):
    ctrl = lm.CTRL[name](p)
    m = p["model"]
    G0 = m["m1"] * m["g"] * m["c"] * math.sin(th0)
    c0 = {"C1": np.zeros(0), "C3": np.zeros(1),
          "C4": np.array([th0, 0.0, 0.0, G0, 0.0, 0.0, G0])}[name]
    y0 = np.array([th0, 0.0])
    r0 = (th0, 0.0, 0.0)
    nc = ctrl.n

    def f(c, y):
        cn, u = ctrl.step(c, y, r0)
        return np.concatenate([cn, [u]])

    eps = 1e-7
    Jc = np.zeros((nc + 1, nc))
    Jy = np.zeros((nc + 1, 2))
    for i in range(nc):
        e = np.zeros(nc); e[i] = eps
        Jc[:, i] = (f(c0 + e, y0) - f(c0 - e, y0)) / (2 * eps)
    for i in range(2):
        e = np.zeros(2); e[i] = eps
        Jy[:, i] = (f(c0, y0 + e) - f(c0, y0 - e)) / (2 * eps)
    return Jc[:nc], Jy[:nc], Jc[nc], Jy[nc], nc


def closed_loop_op(p, pl, name, th0):
    """Same construction as linmodel.closed_loop, at the operating point theta0."""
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
    ix, ixp, iu1, iu2, iu3, ic = 0, 4, 8, 9, 10, 11
    N = 11 + nc
    Acl = np.zeros((N, N))
    Y = np.zeros((2, N))
    Y[:, ixp:ixp + 4] = Ky_x
    Y[:, iu3] = Ky_u
    U = Kuy @ Y
    U[ic:ic + nc] += Kuc
    Acl[ix:ix + 4, ix:ix + 4] = Phi
    Acl[ix:ix + 4, iu2] = G2
    Acl[ix:ix + 4, iu1] = G1
    Acl[ixp:ixp + 4, ix:ix + 4] = np.eye(4)
    Acl[iu1, :] = U
    Acl[iu2, iu1] = 1.0
    Acl[iu3, iu2] = 1.0
    Acl[ic:ic + nc, :] = Acy @ Y
    Acl[ic:ic + nc, ic:ic + nc] += Acc
    Bn = np.zeros(N)
    Bn[iu1] = Kuy[1]
    Bn[ic:ic + nc] = Acy[:, 1]
    return Acl, Bn, U, Kuy[1]


def equiv(p, name, th0, f_hz):
    Acc, Acy, Kuc, Kuy, nc = ctrl_jacobians(p, name, th0)
    Ke, Hv = [], []
    for fh in f_hz:
        w = 2 * math.pi * fh
        z = np.exp(1j * w * T)
        H = Kuy.astype(complex)
        if nc:
            H = H + Kuc @ np.linalg.solve(z * np.eye(nc) - Acc, Acy)
        Ke.append(-(H[0] + H[1] * 1j * w))
        Hv.append(H[1])
    return np.array(Ke), np.array(Hv)


def main():
    p = yaml.safe_load(open(AIF / "config" / "params.yaml"))
    plants = {ld: yaml.safe_load(open(ROOT / "analysis" / f"plant_{ld}.yaml")) for ld in ("L0", "L1", "L2")}
    rows = []
    for ld, pl in plants.items():
        for th0 in (0.0, 0.5, 1.0):
            for name in ("C1", "C3", "C4"):
                Acl, Bn, Cu, Du = closed_loop_op(p, pl, name, th0)
                ms = lm.modes(Acl)
                rho = max(m[0] for m in ms)
                hf = [m for m in ms if m[1] > 5.0 and m[3].imag >= 0]
                wk = min(hf, key=lambda m: m[2])
                lf = [m for m in ms if m[1] <= 5.0]
                slow = max(lf, key=lambda m: m[0]) if lf else None
                tn = float("nan")
                if rho < 1:
                    W = solve_discrete_lyapunov(Acl, np.outer(Bn, Bn))
                    tn = SIGMA_V * math.sqrt(Cu @ W @ Cu + Du ** 2)
                rows.append({"load": ld, "theta0": th0, "ctrl": name, "stable": rho < 1, "max_abs_lambda": rho,
                             "weakest_hf_hz": wk[1], "weakest_hf_damping": wk[2],
                             "slowest_mode_time_const_s": (-T / math.log(slow[0])) if slow and slow[0] < 1 else np.nan,
                             "noise_torque": tn})
    md = pd.DataFrame(rows)
    md.to_csv(OUT / "lin_modes.csv", index=False)
    print(md.to_string(float_format=lambda x: f"{x:.4g}"))

    # equivalent controllers at theta0 = 0 (controller alone)
    f = np.logspace(-1, math.log10(249), 400)
    M = p["model"]["m1"] * p["model"]["L"] ** 2 / 3
    Kp, Kd, X = p["gains"]["Kp"], p["gains"]["Kd"], p["ndob"]["X_inv"]
    K, Hv = {}, {}
    for name in ("C1", "C3", "C4"):
        K[name], Hv[name] = equiv(p, name, 0.0, f)
    # C3 = PID check
    z = np.exp(1j * 2 * np.pi * f * T)
    Pg, Dg, Ig = M * Kp + X * Kd, M * Kd + X, X * Kp
    jw = 1j * 2 * np.pi * f
    mgc = p["model"]["m1"] * p["model"]["g"] * p["model"]["c"]
    pid = M * (Kp + Kd * jw) + X * jw + X * (Kp + Kd * jw) * T / (z - 1) - mgc   # exact discrete form
    print(f"C3 = PID (P {Pg:.3f}, I {Ig:.1f}, D {Dg:.3f}): max relative difference to the exact discrete PID "
          f"{np.max(np.abs(K['C3'] - pid) / np.abs(pid)):.1e}")
    # sine tracking in the linear model (structure of the reference path)
    import copy
    q = copy.deepcopy(p)
    q["friction"]["scale"] = 0.0
    A_, P_ = 0.1, 8.0
    w_ = 2 * math.pi / P_
    ref = lambda k: (A_ * math.sin(w_ * k * T), A_ * w_ * math.cos(w_ * k * T), -A_ * w_ ** 2 * math.sin(w_ * k * T))
    n = int(5 * P_ / T)
    t = np.arange(n) * T + T
    ev = (t >= 16) & (t < 32)
    sim = []
    for ld, pl in plants.items():
        for name in ("C1", "C3", "C4"):
            thr, _, _ = lm.simulate(q, pl, name, ref, n, AGE)
            e = A_ * np.sin(w_ * t) - thr
            Xr = np.column_stack([A_ * w_ * np.cos(w_ * t), A_ * np.sin(w_ * t), np.ones_like(t)])[ev]
            cf = np.linalg.lstsq(Xr, e[ev], rcond=None)[0]
            sim.append({"load": ld, "ctrl": name, "rmse_per_rad": float(np.sqrt(np.mean(e[ev] ** 2)) / A_),
                        "lag_ms": cf[0] * 1e3, "gain_err_pct": cf[1] * 100})
    sd = pd.DataFrame(sim)
    sd.to_csv(OUT / "lin_sine.csv", index=False)
    print(sd.to_string(float_format=lambda x: f"{x:.4g}"))
    sel = [0.125, 1, 5, 10, 20, 50, 100, 200]
    eq = []
    for name in ("C1", "C3", "C4"):
        Ks, Hs = equiv(p, name, 0.0, sel)
        for fh, k_, h_ in zip(sel, Ks, Hs):
            eq.append({"ctrl": name, "f_hz": fh, "Ke_mag": abs(k_), "Ke_phase_deg": np.degrees(np.angle(k_)),
                       "Hv_mag": abs(h_)})
    eqd = pd.DataFrame(eq)
    eqd.to_csv(OUT / "lin_equiv.csv", index=False)
    print(eqd.pivot(index="f_hz", columns="ctrl", values=["Ke_mag", "Hv_mag"]).to_string(float_format=lambda x: f"{x:.3g}"))

    COL = {"C1": "#257de0", "C3": "#f47230", "C4": "#00b894"}
    LS = {"C1": "-", "C3": "-", "C4": "--"}
    LAB = {"C1": "C1 baseline", "C3": "C3 NDOB (= PID)", "C4": "C4 AIF"}
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "legend.frameon": False})
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
    for name in ("C1", "C3", "C4"):
        axs[0].loglog(f, np.abs(K[name]), color=COL[name], ls=LS[name], label=LAB[name])
        axs[1].semilogx(f, np.degrees(np.unwrap(np.angle(K[name]))), color=COL[name], ls=LS[name])
        axs[2].loglog(f, np.abs(Hv[name]), color=COL[name], ls=LS[name], label=LAB[name])
    axs[0].set_title("position error → torque  |K_e| [N·m/rad]", fontsize=9, loc="left")
    axs[1].set_title("phase of K_e [deg]", fontsize=9, loc="left")
    axs[2].set_title("velocity noise → torque  |H_v| [N·m/(rad/s)]", fontsize=9, loc="left")
    for ax in axs:
        ax.set_xlabel("frequency [Hz]")
        ax.axvspan(10, 249, color="#f2f2f2", lw=0)
    axs[2].text(0.66, 0.62, "> 10 Hz band\n(HF torque metric)", transform=axs[2].transAxes, fontsize=7.5, color="#666666")
    axs[0].legend(fontsize=7.5)
    fig.text(0.5, 0.005, "Controllers alone, linearized at θ = 0 with the selected parameters (Δt = 2 ms, up to the "
             "250 Hz Nyquist frequency).", ha="center", color="#666666", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "fig7_equiv_controllers.png", dpi=160)


if __name__ == "__main__":
    main()
