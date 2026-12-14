#!/usr/bin/env python3
"""Discrete-time linear closed-loop model of the rig (06_parameter_selection.md).

Plant: identified two-mass model (tools/fit_plant.py), states
  x = [th_r, w_r, th_L, w_L], input = applied torque, measured: th_r, w_r.
Timing exactly as on the rig (T = 2 ms):
  - the controller at t_k uses the driver reply sampled at t_k - age,
  - its command is applied D after t_k and held (zero-order hold).
Controllers: Python replicas of the C++ update equations (same as
tools/check_trial.py), linearized NUMERICALLY around the operating point, so
the model contains what actually runs (fixed-step Euler, friction branches,
local-linearization gradients of the AIF, ...).
Outputs per configuration: closed-loop eigenvalues (frequency, damping), the
weakest-damped mode above 5 Hz, the dominant low-frequency mode, step-response
overshoot of the linear model, and the rms torque caused by velocity noise.

Used as a library by the selection scripts; run directly for a quick report:
  python3 tools/linmodel.py <plant.yaml> [--age 1.56e-3] [--set key=value ...]
"""
import copy
import math
import sys

import numpy as np
import yaml
from scipy.linalg import expm, solve_discrete_lyapunov

T = 0.002


# ---------------------------------------------------------------- params
def load_params(path, sets=()):
    p = yaml.safe_load(open(path))
    for kv in sets:
        key, val = kv.split("=", 1)
        node = p
        *path_, last = key.split(".")
        for q in path_:
            node = node[int(q)] if isinstance(node, list) else node[q]
        last = int(last) if isinstance(node, list) else last
        try:
            node[last] = float(val)
        except ValueError:
            node[last] = val
    return p


def friction(v, f):
    a = abs(v)
    mag = f["tau_c"] + (f["tau_s"] - f["tau_c"]) * math.exp(-(a / f["v_s"]) ** 2) + f["k_v"] * a
    if f.get("shape", "ramp") == "tanh":
        sw = math.tanh(v / f["eps"])
    else:
        sw = math.copysign(min(max((a - f["v0"]) / (f["v1"] - f["v0"]), 0.0), 1.0), v)
    return f.get("scale", 1.0) * mag * sw


def friction_slope(v, f):
    a = abs(v)
    return f.get("scale", 1.0) * (f["k_v"] - 2 * (f["tau_s"] - f["tau_c"]) * a / f["v_s"] ** 2
                                  * math.exp(-(a / f["v_s"]) ** 2))


# ---------------------------------------------------------------- controllers
class C1:
    n = 0

    def __init__(self, p):
        m, self.f, g = p["model"], p["friction"], p["gains"]
        self.M = m["m1"] * m["L"] ** 2 / 3
        self.mgc = m["m1"] * m["g"] * m["c"]
        self.Kp, self.Kd = g["Kp"], g["Kd"]
        self.ff = g.get("friction_velocity", "reference") == "reference"
        self.lim = p["rig"]["torque_limit"]

    def base(self, y, r):
        th, w = y
        F = friction(r[1] if self.ff else w, self.f)
        return self.M * (r[2] + self.Kp * (r[0] - th) + self.Kd * (r[1] - w)) + self.mgc * math.sin(th) + F

    def step(self, c, y, r):
        return np.zeros(0), self.base(y, r)


class C3(C1):
    n = 1

    def __init__(self, p):
        super().__init__(p)
        nd = p["ndob"]
        self.X = nd["X_inv"]
        self.ell = self.X / self.M
        self.nff = nd.get("friction_velocity", "reference") == "reference"

    def step(self, c, y, r):
        z = c[0]
        th, w = y
        pk = self.X * w
        tau = self.base(y, r) - (z + pk)
        tau_c = min(max(tau, -self.lim), self.lim)
        N = self.mgc * math.sin(th) + friction(r[1] if self.nff else w, self.f)
        z1 = z + T * (-self.ell * z + self.ell * (N - tau_c - pk))
        return np.array([z1]), tau


class C4(C1):
    n = 7  # x0 x1 x2 v0 v1 v2 a

    def __init__(self, p):
        super().__init__(p)
        ap = p["aif"]
        self.ps = [math.exp(ap["log_pi_s"][0]), math.exp(ap["log_pi_s"][1]), 0.0]
        self.px = [math.exp(x) for x in ap["log_pi_x"]]
        self.pv = [math.exp(x) for x in ap["log_pi_v"]]
        self.da = ap["da_s"]
        self.kx, self.kv, self.ka = ap["kappa_x"], ap["kappa_v"], ap["kappa_a"]
        self.aff = ap.get("friction_velocity", "belief") == "reference"

    def step(self, c, y, r):
        x0, x1, x2, v0, v1, v2, a = c
        th, dth = y
        M, Kp, Kd, f = self.M, self.Kp, self.Kd, self.f
        ps, px, pv = self.ps, self.px, self.pv
        G, Gp = self.mgc * math.sin(x0), self.mgc * math.cos(x0)
        F = friction(r[1] if self.aff else x1, f)
        Fp = 0.0 if self.aff else friction_slope(x1, f)
        fg = (v0 - G - F) / M
        eta = M * (r[2] + Kd * (r[1] - x1) + Kp * (r[0] - x0)) + G + F
        es = [th - x0, dth - x1, -x2]
        ex1, ex2 = x2 - fg, (Gp * x1 + Fp * x2 - v1) / M
        ev = [eta - v0, -v1, -v2]
        gx0 = (Gp / M) * px[1] * ex1 - ps[0] * es[0] + (-M * Kp + Gp) * pv[0] * ev[0]
        gx1 = (Fp / M) * px[1] * ex1 + (Gp / M) * px[2] * ex2 - ps[1] * es[1] + (-M * Kd + Fp) * pv[0] * ev[0]
        gx2 = px[1] * ex1 + (Fp / M) * px[2] * ex2 - ps[2] * es[2]
        gv0 = -(1 / M) * px[1] * ex1 - pv[0] * ev[0]
        gv1 = -(1 / M) * px[2] * ex2 - pv[1] * ev[1]
        gv2 = -pv[2] * ev[2]
        n = [x0 + T * (x1 - self.kx * gx0), x1 + T * (x2 - self.kx * gx1), x2 + T * (-self.kx * gx2),
             v0 + T * (v1 - self.kv * gv0), v1 + T * (v2 - self.kv * gv1), v2 + T * (-self.kv * gv2)]
        a1 = min(max(a - T * self.ka * sum(self.da[i] * ps[i] * es[i] for i in range(3)), -self.lim), self.lim)
        return np.array(n + [a1]), a1


CTRL = {"C1": C1, "C3": C3, "C4": C4}


# ---------------------------------------------------------------- plant
def plant_matrices(pl, kg_scale=1.0):
    Jr, IL, k, c, br, bL = pl["J_r"], pl["I_L"], pl["k"], pl["c"], pl["b_r"], pl["b_L"]
    kg = pl["k_g"] * kg_scale
    A = np.array([[0, 1, 0, 0],
                  [-k / Jr, -(c + br) / Jr, k / Jr, c / Jr],
                  [0, 0, 0, 1],
                  [k / IL, c / IL, -(k + kg) / IL, -(c + bL) / IL]])
    B = np.array([0, 1 / Jr, 0, 0])
    return A, B


def flow(A, B, h):
    """state and input maps over a duration h with constant input."""
    if h <= 0:
        return np.eye(4), np.zeros(4)
    Mx = np.zeros((5, 5))
    Mx[:4, :4], Mx[:4, 4] = A * h, B * h
    E = expm(Mx)
    return E[:4, :4], E[:4, 4]


# ---------------------------------------------------------------- closed loop
def closed_loop(p, pl, ctrl_name, age, D=None, kg_scale=1.0):
    """Augmented state X_k = [x_k, x_{k-1}, u_{k-1}, u_{k-2}, u_{k-3}, c_k].
    Returns (Acl, Bnoise, Cu, info) for zero reference at theta = 0."""
    D = pl["D"] if D is None else D
    if not (T <= D < 2 * T and T - age <= D - T):
        raise ValueError("timing assumption: T <= D < 2T and the measurement sample "
                         "falls in the first input piece")
    delta = D - T
    A, B = plant_matrices(pl, kg_scale)
    # x_{k+1} = Phi x_k + G2 u_{k-2} + G1 u_{k-1}
    P1, g1 = flow(A, B, T - delta)        # u_{k-1} over the last T - delta
    Pd, gd = flow(A, B, delta)            # u_{k-2} over the first delta
    Phi = P1 @ Pd
    G2 = P1 @ gd
    G1 = g1
    # measurement at t_k - age from x_{k-1} with u_{k-3} applied
    Pm, gm = flow(A, B, T - age)
    Cy = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])
    Ky_x = Cy @ Pm                         # y_k = Ky_x x_{k-1} + Ky_u u_{k-3}
    Ky_u = Cy @ gm

    ctrl = CTRL[ctrl_name](p)
    nc = ctrl.n
    c0 = np.zeros(nc)
    r0 = (0.0, 0.0, 0.0)
    y0 = np.zeros(2)
    eps = 1e-7

    def f(c, y):
        cn, u = ctrl.step(c, y, r0)
        return np.concatenate([cn, [u]])

    base = f(c0, y0)
    Jc = np.zeros((nc + 1, nc))
    Jy = np.zeros((nc + 1, 2))
    for i in range(nc):
        e = np.zeros(nc); e[i] = eps
        Jc[:, i] = (f(c0 + e, y0) - f(c0 - e, y0)) / (2 * eps)
    for i in range(2):
        e = np.zeros(2); e[i] = eps
        Jy[:, i] = (f(c0, y0 + e) - f(c0, y0 - e)) / (2 * eps)
    Acc, Acy = Jc[:nc], Jy[:nc]          # c_{k+1} = Acc c_k + Acy y_k
    Kuc, Kuy = Jc[nc], Jy[nc]            # u_k = Kuc c_k + Kuy y_k

    # indices
    ix, ixp, iu1, iu2, iu3, ic = 0, 4, 8, 9, 10, 11
    N = 11 + nc
    Acl = np.zeros((N, N))
    # y_k as a row map over X_k
    Y = np.zeros((2, N))
    Y[:, ixp:ixp + 4] = Ky_x
    Y[:, iu3] = Ky_u
    U = Kuy @ Y                           # u_k = U X_k (+ Kuc c_k)
    U[ic:ic + nc] += Kuc
    Acl[ix:ix + 4, ix:ix + 4] = Phi
    Acl[ix:ix + 4, iu2] = G2
    Acl[ix:ix + 4, iu1] = G1
    Acl[ixp:ixp + 4, ix:ix + 4] = np.eye(4)
    Acl[iu1, :] = U                       # u_k becomes u_{k-1} of the next step
    Acl[iu2, iu1] = 1.0
    Acl[iu3, iu2] = 1.0
    Acl[ic:ic + nc, :] = Acy @ Y
    Acl[ic:ic + nc, ic:ic + nc] += Acc
    # velocity measurement noise enters y_k[1]
    Bn = np.zeros(N)
    Bn[iu1] = Kuy[1]
    Bn[ic:ic + nc] = Acy[:, 1]
    Cu = U.copy()
    Du = Kuy[1]
    return Acl, Bn, Cu, Du, ctrl


def modes(Acl):
    lam = np.linalg.eigvals(Acl)
    out = []
    for l in lam:
        if abs(l) < 1e-9:
            continue
        s = np.log(l + 0j) / T
        fhz = abs(s.imag) / (2 * math.pi)
        wn = abs(s)
        zeta = -s.real / wn if wn > 0 else 1.0
        out.append((abs(l), fhz, zeta, l))
    return out


def report(p, pl, ctrl_name, age, D=None, sigma_v=0.05):
    Acl, Bn, Cu, Du, _ = closed_loop(p, pl, ctrl_name, age, D)
    ms = modes(Acl)
    rho = max(m[0] for m in ms)
    stable = rho < 1.0
    hf = [m for m in ms if m[1] > 5.0 and m[3].imag >= 0]
    weakest_hf = min(hf, key=lambda m: m[2]) if hf else None
    tau_rms = float("nan")
    if stable:
        W = solve_discrete_lyapunov(Acl, np.outer(Bn, Bn))
        tau_rms = sigma_v * math.sqrt(Cu @ W @ Cu + Du ** 2)
    return {"stable": stable, "rho": rho, "weakest_hf": weakest_hf, "modes": ms, "tau_noise": tau_rms}


def main():
    pl = yaml.safe_load(open(sys.argv[1]))
    sets = [sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--set"]
    age = float(sys.argv[sys.argv.index("--age") + 1]) if "--age" in sys.argv else 1.56e-3
    p = load_params(sys.argv[sys.argv.index("--params") + 1] if "--params" in sys.argv
                    else "config/params.yaml", sets)
    for c in ("C1", "C3", "C4"):
        r = report(p, pl, c, age)
        w = r["weakest_hf"]
        print(f"{c}: {'stable' if r['stable'] else 'UNSTABLE'} (max |lambda| {r['rho']:.4f}); "
              f"weakest mode above 5 Hz: {w[1]:.1f} Hz, damping {w[2]:.3f}; "
              f"torque noise from sigma_v 0.05: {r['tau_noise']:.3f} N m rms")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- time response
def simulate(p, pl, ctrl_name, ref, n_steps, age, D=None, kg_scale=1.0):
    """Linear plant with the rig timing, NONLINEAR controller replica.
    ref(k) -> (theta_d, theta_d', theta_d''). Returns arrays th_r, th_L, u."""
    D = pl["D"] if D is None else D
    delta = D - T
    A, B = plant_matrices(pl, kg_scale)
    P1, g1 = flow(A, B, T - delta)
    Pd, gd = flow(A, B, delta)
    Pm, gm = flow(A, B, T - age)
    ctrl = CTRL[ctrl_name](p)
    if ctrl_name == "C4":
        ap = p["aif"]
        c = np.array(list(map(float, ap["init_mu_x"])) + list(map(float, ap["init_mu_v"])) + [float(ap["init_a"])])
    else:
        c = np.zeros(ctrl.n)
    x = np.zeros(4); xp = np.zeros(4); u1 = u2 = u3 = 0.0
    lim = p["rig"]["torque_limit"]
    th_r, th_L, us = [], [], []
    for k in range(n_steps):
        xm = Pm @ xp + gm * u3
        y = xm[:2]
        c, u = ctrl.step(c, y, ref(k))
        u = min(max(u, -lim), lim)
        xn = P1 @ (Pd @ x + gd * u2) + g1 * u1
        xp, x = x, xn
        u3, u2, u1 = u2, u1, u
        th_r.append(x[0]); th_L.append(x[2]); us.append(u)
    return np.array(th_r), np.array(th_L), np.array(us)


def step_metrics(th, amp, k0):
    seg = th[k0:] / amp
    over = max(0.0, seg.max() - 1.0) * 100
    above = np.where(seg >= 0.95)[0]
    t95 = above[0] * T if len(above) else float("nan")
    return over, t95
