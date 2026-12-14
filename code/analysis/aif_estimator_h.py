#!/usr/bin/env python3
"""Feasibility test, part 2 (2026-12-08, exploratory, offline; analysis code outside the code hash):
hierarchical active-inference disturbance estimator with a learned disturbance model.

  cd code/analysis && python3 aif_estimator_h.py
  -> data_r1/analysis/results/AEH_train.csv   hyper-parameter selection (pre-check trials only)
     data_r1/analysis/results/AEH_calib.csv   parameters learned on the calibration trials (E1 r01 sine, per load)
                                              and on the pre-check E1 sine trials (L0, L1: day-to-day check)
     data_r1/analysis/results/AEH_test.csv    per evaluation trial (E1 r02-r10, E4): accuracy, noise, parameters

Generative model (action in the model, unlike the controller of the paper, R3-5), T = 2 ms:
  level 1  theta measured with high precision (mu_theta = theta),
           omega' = (a - G0 sin(theta) - F_hat(omega) - d) / M_hat,  omega measured with precision pi_s1,
  level 2  d = m(phi; theta, omega) + e,  m = phi_g sin(theta) + phi_f F_hat(omega)  (payload gravity, friction
           scale error), e a slowly varying unexplained disturbance;
  level 3  phi with a broad prior (learning) or the posterior of a calibration trial (prior mode).
Inference (gradient descent on the Laplace free energy, discrete):
  w-   = mu_w + T [a_(k-1-delta) - G0 sin(theta_(k-1)) - F_hat(mu_w) - mu_d] / M_hat
  mu_w = w- + K_w (w_k - w-)                                   K_w = pi_s1 / (pi_s1 + pi_w)
  mu_d = mu_d + phi . (x_k - x_(k-1)) - beta_d M_hat (w_k - w-)  the disturbance moves as the learned model predicts;
                                                                 the prediction error corrects the rest
  phi  = phi + (T/tau_p) R^-1 x_k (mu_d - phi . x_k)            natural-gradient (variational Laplace) learning,
                                                                 R = running <x x^T> over tau_p;  x = [sin(theta), F_hat(mu_w)]
Modes: plain (phi = 0, no learning: then the estimator is a disturbance observer; at K_w = 1 it is exactly an NDOB
with beta = beta_d), online (phi from 0, learning on), prior (phi from the calibration trial, frozen).
Classical counterpart with the same model: N+model = m(phi_cal; theta, theta_d') + LPF_beta(tau_hat_d - m), the
deployed NDOB (beta = 25 1/s) given the same learned model (LPF in the NDOB's own causal discretization).
Hyper-parameters (K_w, beta_d, delta) by the prediction-error method (min mean squared w_k - w-, the free energy of
the innovations form) on the pre-check trials in online mode; tau_p = 8 s (one reference period) fixed a priori.
Ground truth for phi_g: link-side gravity coefficient from the sensor regression (E1_regression.csv) minus G0;
for the friction scale 1 + phi_f: command - sensor friction bins (07 section 9.1, about 0.8).
"""
import itertools

import numpy as np
import pandas as pd

from analyze_all import NAME, OUT, ROOT, friction, hp, load, lp, replay_aif_belief, replay_ndob, rms, windows

PRE = ROOT / "precheck"
TAU_P = 8.0


def run(p, d, Kw, beta_d, delta, tau_p, phi0=None, learn=True, structured=True):
    """Vectorized over configurations (1-D arrays of equal length nc). Returns per-tick arrays (n, nc)."""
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
    p0, p1 = (np.zeros(nc), np.zeros(nc)) if phi0 is None else (np.full(nc, phi0[0]), np.full(nc, phi0[1]))
    mu_w = np.full(nc, w[0])
    x0p, x1p = sth[0], friction(mu_w, fr)
    mu_d = np.full(nc, float(np.mean(a[:50]) - G0 * sth[0]))     # start at the rest residual
    r00, r01, r11 = np.full(nc, 1e-2), np.zeros(nc), np.full(nc, 1e-2)
    out = {k: np.empty((n, nc)) for k in ("mu_d", "mu_w", "innov", "dg", "df")}
    innov = np.zeros(nc)
    for k in range(n):
        if k > 0:
            ia = np.maximum(k - 1 - delta, 0)
            w_pred = mu_w + T * (a[ia] - G0 * sth[k - 1] - friction(mu_w, fr) - mu_d) / M
            innov = w[k] - w_pred
            mu_w = w_pred + Kw * innov
            x0, x1 = sth[k], friction(mu_w, fr)
            if structured:
                mu_d = mu_d + p0 * (x0 - x0p) + p1 * (x1 - x1p)
            mu_d = mu_d - beta_d * M * innov
            if learn:
                r00 += lam * (x0 * x0 - r00)
                r01 += lam * (x0 * x1 - r01)
                r11 += lam * (x1 * x1 - r11)
                err = mu_d - p0 * x0 - p1 * x1
                a00, a11 = r00 + 1e-4, r11 + 1e-4
                det = a00 * a11 - r01 * r01
                g0, g1 = x0 * err, x1 * err
                p0 = p0 + lam * (a11 * g0 - r01 * g1) / det
                p1 = p1 + lam * (-r01 * g0 + a00 * g1) / det
            x0p, x1p = x0, x1
        out["mu_d"][k], out["mu_w"][k], out["innov"][k] = mu_d, mu_w, innov
        out["dg"][k], out["df"][k] = p0, p1
    return out


def lpf_ndob(x, beta, dt):
    """First-order low-pass in the NDOB's discretization: output at k uses input up to k-1."""
    y = np.empty_like(x)
    s = float(x[0])
    for k in range(len(x)):
        y[k] = s
        s += dt * beta * (x[k] - s)
    return y


def trials(root, exps=("E1", "E4")):
    for f in sorted(root.glob("2026*/E*")):
        mm = NAME.match(f.name)
        if not mm:
            continue
        exp, ld, ctrl, var, traj, rep = mm.groups()
        if exp in exps and ctrl in ("C1", "C3", "C4") and not var:
            yield f, dict(trial=f.name, exp=exp, load=ld, run=ctrl, traj=traj, rep=int(rep))


def train():
    grid = list(itertools.product((0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0), (1, 2, 3, 5, 10, 20, 40), (0, 1, 2)))
    Kw, bd, dl = map(np.array, zip(*grid))
    acc = np.zeros(len(grid))
    n_tr = 0
    for f in sorted(PRE.glob("2026*/E*")):
        mm = NAME.match(f.name)
        if not mm or mm.group(3) not in ("C1", "C3", "C4"):
            continue
        p, meta, d = load(f)
        o = run(p, d, Kw, bd, dl, np.full(len(Kw), TAU_P))
        acc += np.mean(o["innov"][d["t"] >= 1.0] ** 2, axis=0)
        n_tr += 1
        print(f"\rtrain {n_tr}", end="", flush=True)
    print()
    tr = pd.DataFrame({"K_w": Kw, "beta_d": bd, "delta": dl, "mse_innov": acc / n_tr}).sort_values("mse_innov")
    tr.to_csv(OUT / "AEH_train.csv", index=False)
    return tr, n_tr


def calibrate(hp_):
    """phi learned online on one sine trial (mean over its last 8 s) per load: E1 r01 C3 run; pre-check E1 sine."""
    rows = []
    srcs = [(f, info, "E1 r01") for f, info in trials(ROOT, ("E1",)) if info["rep"] == 1 and info["traj"] == "sine"]
    srcs += [(f, info, "precheck") for f, info in trials(PRE, ("E1",)) if info["traj"] == "sine"]
    for f, info, src in srcs:
        p, meta, d = load(f)
        o = run(p, d, [hp_["K_w"]], [hp_["beta_d"]], [hp_["delta"]], [TAU_P])
        last = d["t"] >= d["t"][-1] - 8.0
        rows.append(dict(info, source=src, phi_g=float(o["dg"][last, 0].mean()), phi_f=float(o["df"][last, 0].mean()),
                         phi_g_sd_last=float(o["dg"][last, 0].std())))
    cal = pd.DataFrame(rows)
    cal.to_csv(OUT / "AEH_calib.csv", index=False)
    return cal


def evaluate(hp_, cal):
    prior = cal[(cal.source == "E1 r01") & (cal.run == "C3")].set_index("load")[["phi_g", "phi_f"]]
    rows = []
    for f, info in trials(ROOT):
        if info["exp"] == "E1" and info["rep"] == 1:
            continue                                  # calibration trials are not evaluated
        p, meta, d = load(f)
        dt = 1.0 / p["rig"]["control_hz"]
        t, th = d["t"], d["theta"]
        m = p["model"]
        M = m["m1"] * m["L"] ** 2 / 3
        fr = p["friction"]
        w = (t >= 5.0) & (t < 25.0) if info["traj"] == "hold" else windows(p, t, info["traj"])
        r3 = lp(d["tau_ctrl"] - m["m1"] * m["g"] * m["c"] * np.sin(th)) - M * np.gradient(lp(d["dtheta"]), t)
        ph = prior.loc[info["load"]].to_numpy()
        args = ([hp_["K_w"]], [hp_["beta_d"]], [hp_["delta"]])
        oo = {"plain": run(p, d, *args, [TAU_P], learn=False, structured=False),
              "online": run(p, d, *args, [TAU_P]),
              "prior": run(p, d, *args, [TAU_P], phi0=ph, learn=False)}
        est = {k: o["mu_d"][:, 0] + friction(o["mu_w"][:, 0], fr) for k, o in oo.items()}
        FN = friction(d["dtheta_d"], fr)
        estN = replay_ndob(p, d, dt)
        beta = p["ndob"]["X_inv"] / M
        mN = ph[0] * np.sin(th) + ph[1] * FN
        est["N"] = estN + FN
        est["N+model"] = estN + mN - lpf_ndob(mN, beta, dt) + FN
        muv, mux1 = replay_aif_belief(p, d, dt)
        est["A"] = d["tau_ctrl"] - muv + friction(mux1, fr)
        r = dict(info, r3_rms=rms(r3[w]))
        for k, e in est.items():
            r[f"rmse_{k}"] = rms((lp(e) - r3)[w])
            r[f"hf_{k}"] = float(np.std(hp(e)[w]))
        last = t >= t[-1] - 8.0
        r["phi_g_online_end"] = float(oo["online"]["dg"][last, 0].mean())
        r["phi_f_online_end"] = float(oo["online"]["df"][last, 0].mean())
        if info["traj"] == "hold":           # E4: does online learning absorb the injected step into the payload?
            for a_, b_ in ((4.0, 5.0), (9.0, 10.0), (14.0, 15.0)):
                r[f"phi_g_online_{a_:g}-{b_:g}s"] = float(oo["online"]["dg"][(t >= a_) & (t < b_), 0].mean())
            o = oo["prior"]
            e_rem = o["mu_d"][:, 0] - (ph[0] * np.sin(th) + ph[1] * friction(o["mu_w"][:, 0], fr))
            base = (t >= 4.0) & (t < 5.0)
            r["rem_prior_step_change"] = float(np.mean(e_rem[(t >= 9.0) & (t < 10.0)]) - np.mean(e_rem[base]))
        rows.append(r)
        print(f"\rtest {len(rows)}", end="", flush=True)
    print()
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    tr, n_tr = train()
    print(f"pre-check trials used: {n_tr}")
    print(tr.head(10).to_string(index=False))
    best = tr.iloc[0]
    hp_ = {"K_w": float(best.K_w), "beta_d": float(best.beta_d), "delta": int(best.delta)}
    print("selected", hp_)
    cal = calibrate(hp_)
    reg = pd.read_csv(OUT / "E1_regression.csv").groupby("load")[["sensor_K", "cmd_K"]].mean()
    print(cal.groupby(["source", "load", "run"])[["phi_g", "phi_f"]].mean().round(4))
    print("reference payload part (K - G0):", (reg - 1.0322).round(4).to_dict())
    te = evaluate(hp_, cal)
    te.to_csv(OUT / "AEH_test.csv", index=False)
    ks = ["plain", "online", "prior", "N", "N+model", "A"]
    g = te.groupby(["exp", "traj", "load", "run"])
    print(g[[f"rmse_{k}" for k in ks]].mean().round(4).to_string())
    print(g[[f"hf_{k}" for k in ks]].mean().round(4).to_string())
    print(te[te.traj == "sine"].groupby("load")[["phi_g_online_end", "phi_f_online_end"]].agg(["mean", "std"]).round(4))
    e4 = te[te.exp == "E4"]
    print(e4[[c for c in te.columns if c.startswith(("phi_g_online_", "rem_prior"))] + ["run"]].round(3).to_string())


if __name__ == "__main__":
    main()
