#!/usr/bin/env python3
"""Offline check of trial folders, independent of the C++ code.

For every trial it re-computes the controller from the logged signals with the
trial's own params.yaml (plus the overrides in meta.yaml) and compares:
  C1  tau_base of manuscript (8) (S3 check)
  C3  tau_base, and the observer (11) replayed from z0 with the logged
      theta, theta' and APPLIED torque -> d_hat; plan 6 V2: RMS diff < 0.01 N*m
  C4  the whole AIF (13)-(20) replayed from its initial values with the logged
      theta, theta' and reference (scalar formulas, local linearization);
      plan 6 V4: d a/dt regressed on eps_s0, eps_s1 -> -kappa_a e^7, -kappa_a e^6
      within 1 %, and eps_v0 + mu_v = eta (15) (residual ~ 0)
It also checks the loop order of plan 3.2 and, for step trials, prints the
steady-state error of the top hold (plan 6 V3: < 0.01 rad for C3 with L1).

usage: python3 tools/check_trial.py <trial folder> [<trial folder> ...]
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def load(folder):
    folder = Path(folder)
    params = yaml.safe_load((folder / "params.yaml").read_text())
    meta = yaml.safe_load((folder / "meta.yaml").read_text())
    for key, value in (meta.get("overrides") or {}).items():
        node = params
        *path, last = key.split(".")
        for p in path:
            node = node[int(p)] if isinstance(node, list) else node[p]
        last = int(last) if isinstance(node, list) else last
        try:
            node[last] = float(value)
        except (TypeError, ValueError):
            node[last] = value
    try:
        df = pd.read_csv(folder / "data.csv", comment="#")
    except pd.errors.EmptyDataError:  # trial stopped before the loop (still recorded, plan 4)
        return params, meta, {"t": np.array([])}
    return params, meta, {c: df[c].to_numpy() for c in df.columns}


def friction(v, f):
    a = np.abs(v)
    mag = f["tau_c"] + (f["tau_s"] - f["tau_c"]) * np.exp(-(a / f["v_s"]) ** 2) + f["k_v"] * a
    shape = f.get("shape", "tanh")  # trials before 2026-12-04 used tanh
    if shape == "tanh":
        sw = np.tanh(v / f["eps"])
    elif shape == "ramp":
        sw = np.sign(v) * np.clip((a - f["v0"]) / (f["v1"] - f["v0"]), 0.0, 1.0)
    else:
        raise ValueError(f"unknown friction shape {shape}")
    return f.get("scale", 1.0) * mag * sw


def friction_slope(v, f):
    """(7): slope of the moving branch."""
    a = np.abs(v)
    return f.get("scale", 1.0) * (f["k_v"] - 2 * (f["tau_s"] - f["tau_c"]) * a / f["v_s"] ** 2
                                  * np.exp(-(a / f["v_s"]) ** 2))


def check_aif(params, d, M, dt, lim, item):
    m, f, g, ap = params["model"], params["friction"], params["gains"], params["aif"]
    mgc = m["m1"] * m["g"] * m["c"]
    Kp, Kd = g["Kp"], g["Kd"]
    ps = [math.exp(ap["log_pi_s"][0]), math.exp(ap["log_pi_s"][1]), 0.0]
    px = [math.exp(x) for x in ap["log_pi_x"]]
    pv = [math.exp(x) for x in ap["log_pi_v"]]
    da = ap["da_s"]
    kx, kv, ka = ap["kappa_x"], ap["kappa_v"], ap["kappa_a"]
    ref_f = ap.get("friction_velocity", "belief") == "reference"
    x = list(map(float, ap["init_mu_x"]))
    v = list(map(float, ap["init_mu_v"]))
    a = float(ap["init_a"])
    n = len(d["t"])
    A = np.empty(n)
    X = np.empty((n, 3))
    V = np.empty((n, 3))
    for k in range(n):
        X[k], V[k] = x, v  # belief used in tick k (logged as mu_x*, mu_v*)
        th, dth = d["theta"][k], d["dtheta"][k]
        r0, r1, r2 = d["theta_d"][k], d["dtheta_d"][k], d["ddtheta_d"][k]
        G, Gp = mgc * math.sin(x[0]), mgc * math.cos(x[0])
        vf = r1 if ref_f else x[1]
        F = float(friction(np.array([vf]), f)[0])
        Fp = 0.0 if ref_f else float(friction_slope(np.array([x[1]]), f)[0])
        fg = (v[0] - G - F) / M                                       # (14)
        eta = M * (r2 + Kd * (r1 - x[1]) + Kp * (r0 - x[0])) + G + F  # (15)
        es = [th - x[0], dth - x[1], -x[2]]                           # (16)
        ex1, ex2 = x[2] - fg, (Gp * x[1] + Fp * x[2] - v[1]) / M
        ev = [eta - v[0], -v[1], -v[2]]
        gx0 = (Gp / M) * px[1] * ex1 - ps[0] * es[0] + (-M * Kp + Gp) * pv[0] * ev[0]
        gx1 = (Fp / M) * px[1] * ex1 + (Gp / M) * px[2] * ex2 - ps[1] * es[1] + (-M * Kd + Fp) * pv[0] * ev[0]
        gx2 = px[1] * ex1 + (Fp / M) * px[2] * ex2 - ps[2] * es[2]
        gv0 = -(1 / M) * px[1] * ex1 - pv[0] * ev[0]
        gv1 = -(1 / M) * px[2] * ex2 - pv[1] * ev[1]
        gv2 = -pv[2] * ev[2]
        x = [x[0] + dt * (x[1] - kx * gx0), x[1] + dt * (x[2] - kx * gx1), x[2] + dt * (-kx * gx2)]
        v = [v[0] + dt * (v[1] - kv * gv0), v[1] + dt * (v[2] - kv * gv1), v[2] + dt * (-kv * gv2)]
        a = min(max(a - dt * ka * sum(da[i] * ps[i] * es[i] for i in range(3)), -lim), lim)  # (19)-(20)
        A[k] = a
    da_ = np.max(np.abs(A - d["a"]))
    dx = np.max(np.abs(X - np.column_stack([d["mu_x0"], d["mu_x1"], d["mu_x2"]])))
    dv = np.max(np.abs(V - np.column_stack([d["mu_v0"], d["mu_v1"], d["mu_v2"]])))
    item(da_ < 1e-5 and dx < 1e-5 and dv < 1e-4,
         f"AIF (13)-(20) replayed from the initial values: max |a diff| {da_:.1e} N*m, "
         f"|mu_x diff| {dx:.1e}, |mu_v diff| {dv:.1e}")
    item(np.array_equal(d["tau_raw"], d["a"]), "tau_raw = a (the action is the torque command)")
    # V4: action law (19) by regression over unclamped ticks
    ad = np.diff(d["a"]) / dt
    free = (np.abs(d["a"][1:]) < lim) & (np.abs(d["a"][:-1]) < lim)
    E = np.column_stack([d["eps_s0"][1:], d["eps_s1"][1:]])[free]
    coef, *_ = np.linalg.lstsq(E, ad[free], rcond=None)
    want = np.array([-ka * ps[0], -ka * ps[1]])
    rel = np.max(np.abs(coef / want - 1))
    item(rel < 0.01, f"V4: d a/dt = {coef[0]:.2f} eps_s0 + {coef[1]:.2f} eps_s1 "
                     f"(want {want[0]:.2f}, {want[1]:.2f}; max rel. error {rel:.1e} < 1 %)")
    r0, r1, r2 = d["theta_d"], d["dtheta_d"], d["ddtheta_d"]
    x0, x1 = d["mu_x0"], d["mu_x1"]
    F = friction(r1 if ref_f else x1, f)
    eta = M * (r2 + Kd * (r1 - x1) + Kp * (r0 - x0)) + mgc * np.sin(x0) + F
    res = np.max(np.abs(d["eps_v0"] + d["mu_v0"] - eta))
    item(res < 1e-6, f"V4: eps_v0 + mu_v = eta (15), max residual {res:.1e} N*m")
    print(f"  AIF: tau_hat_d = a - mu_v ranges {np.min(d['tau_hat_d']):+.3f} .. "
          f"{np.max(d['tau_hat_d']):+.3f} N*m; max |mu_x - theta| {np.max(np.abs(x0 - d['theta'])):.4f} rad")


def check(folder):
    params, meta, d = load(folder)
    if len(d["t"]) == 0:
        print(f"{folder}: {meta['controller']} {meta['trajectory']} load {meta['load']}"
              f" - no data: {meta['result']['stop_reason']}")
        return True
    m, f, g = params["model"], params["friction"], params["gains"]
    lim = params["rig"]["torque_limit"]
    dt = 1.0 / params["rig"]["control_hz"]
    M_hat = m["m1"] * m["L"] ** 2 / 3.0
    G = m["m1"] * m["g"] * m["c"] * np.sin(d["theta"])
    ff = g.get("friction_velocity", "measured") == "reference"
    F = friction(d["dtheta_d"] if ff else d["dtheta"], f)
    e = d["theta_d"] - d["theta"]
    de = d["dtheta_d"] - d["dtheta"]
    tau_base = M_hat * (d["ddtheta_d"] + g["Kp"] * e + g["Kd"] * de) + G + F
    ctrl = meta["controller"]

    res = []

    def item(ok, text):
        res.append(bool(ok))
        print(f"  [{'ok' if ok else 'FAIL'}] {text}")

    print(f"{folder}: {ctrl} {meta['trajectory']} load {meta['load']}"
          f" ({len(d['t'])} rows, code {str(meta['code_hash'])[:12]})")
    r = meta["result"]
    if ctrl not in ("C1", "C3", "C4"):
        print("  controller not covered, skipped")
        return True

    if ctrl == "C4":
        check_aif(params, d, M_hat, dt, lim, item)
    else:
        diff = np.max(np.abs(tau_base - d["tau_base"]))
        item(diff < 1e-6, f"tau_base (8) recomputed: max |diff| {diff:.1e} N*m")
    if ctrl == "C4":
        pass
    elif ctrl == "C1":
        item(np.array_equal(d["tau_raw"], d["tau_base"]), "C1: tau_raw = tau_base")
    else:
        nd = params["ndob"]
        X = nd["X_inv"]
        ell = X / M_hat
        nff = nd.get("friction_velocity", "measured") == "reference"
        N = m["m1"] * m["g"] * m["c"] * np.sin(d["theta"]) + \
            friction(d["dtheta_d"] if nff else d["dtheta"], f)
        p = X * d["dtheta"]
        z = np.empty_like(p)
        zk = float(nd.get("z0", 0.0))
        tau_in = d["tau_ctrl"]
        for k in range(len(p)):
            z[k] = zk
            zk = zk + dt * (-ell * zk + ell * (N[k] - tau_in[k] - p[k]))
        d_hat = z + p
        rms = math.sqrt(np.mean((d_hat - d["d_hat"]) ** 2))
        item(rms < 0.01, f"V2: observer (11) replayed from z0 = {nd.get('z0', 0.0)}: "
                         f"RMS |d_hat diff| {rms:.1e} N*m (< 0.01)")
        item(np.max(np.abs(d["tau_raw"] - (d["tau_base"] - d["d_hat"]))) < 1e-6,
             "C3: tau_raw = tau_base - d_hat (12)")
        item(np.array_equal(d["tau_obs_in"], d["tau_ctrl"]),
             "observer input = applied tau_ctrl (after the limit, without d_inj)")
    item(np.max(np.abs(d["tau_ctrl"] - np.clip(d["tau_raw"], -lim, lim))) < 1e-6,
         f"tau_ctrl = sat(tau_raw), limit {lim}")
    item(np.max(np.abs(d["tau_motor"] - np.clip(d["tau_ctrl"] + d["d_inj"], -lim, lim))) < 1e-6,
         "tau_motor = sat(tau_ctrl + d_inj)")
    item(np.all(np.diff(d["motor_count"]) == 1), "one motor reply per tick")
    item(np.max(np.abs(d["tau_sent"] - d["tau_motor"])) <= 65 / 4095 + 1e-6,
         "tau_sent within 1/2 LSB of tau_motor")

    print(f"  result: {'completed' if r['completed'] else 'STOPPED: ' + str(r['stop_reason'])}, "
          f"max |tau_raw| {float(r['max_abs_tau_raw']):.2f} N*m, saturated {r['sat_ticks']} ticks")
    print(f"  tracking: max |e| {np.max(np.abs(e)):.4f} rad, RMS {math.sqrt(np.mean(e**2)):.4f} rad,"
          f" final e {e[-1]:+.4f} rad;  dt max {np.max(d['dt_actual_us']):.0f} us")
    if meta["trajectory"] == "step":
        st = params["reference"]["step"]
        t = d["t"]
        t_top = st["hold_before"] + st["hold_high"]
        last = (t >= t_top - 0.5) & (t < t_top)
        if last.any():
            ess = np.mean(np.abs(e[last]))
            print(f"  step: e_ss (mean |e| over the last 0.5 s at the top) {ess:.4f} rad, "
                  f"theta {np.mean(d['theta'][last]):.4f} (target {st['amplitude']})")
    if ctrl == "C3":
        print(f"  NDOB: tau_hat_d = -d_hat ranges {np.min(d['tau_hat_d']):+.3f} .. "
              f"{np.max(d['tau_hat_d']):+.3f} N*m")
    return all(res)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    ok = all([check(f) for f in sys.argv[1:]])
    print("PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)
