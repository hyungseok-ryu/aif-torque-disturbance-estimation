#!/usr/bin/env python3
"""Analysis of the re-run experiments (04_experiment_plan.md section 7).

  python3 code/analysis/analyze_all.py            # all experiment trials in data_r1/2026*/
  -> data_r1/analysis/results/trial_metrics.csv (one row per trial)
     data_r1/analysis/results/*.csv             (summary tables, statistics)

Analysis code, not part of the experiment code hash (it produces no data).

Conventions
- Filter: ONE filter for every compared signal, 4th-order Butterworth 6 Hz,
  zero phase (filtfilt), as decided 2026-12-04. Tracking errors use the raw
  encoder position (resolution 3.8e-4 rad) for all controllers alike; the step
  rise time uses the filtered position (manuscript Table 2 definition).
- Step metrics (manuscript Table 2): window T = 2 s after the step; t_r 5 -> 95 %
  on the filtered position; t_s: |e| stays within 2 % of the step to the end of
  the window; e_ss: mean |e| over the last 0.5 s of the window; IAE over the
  window; overshoot, peak velocity (filtered), peak torque.
- Sine metrics: cycles 3-4 (params reference.sine.eval_cycles): position RMSE,
  velocity RMSE (filtered velocity), max |e|.
- High-frequency torque: rms of the 10 Hz high-pass of the motor command in the
  evaluation window (control-signal vibration; the quantity behind the damping /
  noise spec of 06_parameter_selection.md).
- Measured torque: tau_meas = -(sensor_raw - sensor_zero): the sensor reads the
  link-side torque with a negative sign (E0-c regression: -1.61 sin(theta) on L1).
- Disturbance reference (plan section 7; differs from manuscript (27), which also
  subtracts F): tau_ref = LP[tau_meas - G_hat(theta)] - M_hat d/dt LP[theta'].
  Every component is filtered exactly once.
- Estimates in the tau_d convention (tau_d = tau - M_hat theta'' - G_hat - F):
  NDOB  tau_hat_N = -d_hat, observer (11) replayed on the run (input tau_ctrl,
        friction at the reference velocity, as implemented);
  AIF   tau_hat_A = tau_ctrl - mu_v, belief (13)-(18) replayed on the run (the
        belief does not use the action, so it can be replayed passively).
  On its own run each replay equals the logged estimate (checked below); on the
  other runs it gives the "same motion" comparison of plan T6.
- E4: reference = tau_ref - d_inj (the controllers do not know d_inj).
"""
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from scipy.signal import butter, filtfilt

AIF = (Path(__file__).resolve().parents[2] / "code/aif_exp")
sys.path.insert(0, str(AIF / "tools"))
from check_trial import friction, load  # noqa: E402  (applies the trial overrides)

ROOT = (Path(__file__).resolve().parents[2] / "data_r1")
OUT = ROOT / "analysis" / "results"
FS = 500.0
B6, A6 = butter(4, 6.0 / (FS / 2))
BH, AH = butter(4, 10.0 / (FS / 2), "high")
NAME = re.compile(r"^(E\w+?)_(L\d)_(C\d|ZERO|PULSE)(?:_(.+?))?_(sine|step|hold|rest)_r(\d+)$")


def lp(x):
    return filtfilt(B6, A6, x)


def hp(x):
    return filtfilt(BH, AH, x)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


# ------------------------------------------------------------------ replays
def replay_ndob(p, d, dt):
    m, f, nd = p["model"], p["friction"], p["ndob"]
    M = m["m1"] * m["L"] ** 2 / 3
    X = nd["X_inv"]
    ell = X / M
    N = m["m1"] * m["g"] * m["c"] * np.sin(d["theta"]) + friction(d["dtheta_d"], f)
    pp = X * d["dtheta"]
    tau = d["tau_ctrl"]
    z = np.empty_like(pp)
    zk = float(nd.get("z0", 0.0))
    for k in range(len(pp)):
        z[k] = zk
        zk = zk + dt * (-ell * zk + ell * (N[k] - tau[k] - pp[k]))
    return -(z + pp)


def replay_aif_belief(p, d, dt):
    m, f, g, ap = p["model"], p["friction"], p["gains"], p["aif"]
    M = m["m1"] * m["L"] ** 2 / 3
    mgc = m["m1"] * m["g"] * m["c"]
    Kp, Kd = g["Kp"], g["Kd"]
    ps = [math.exp(ap["log_pi_s"][0]), math.exp(ap["log_pi_s"][1]), 0.0]
    px = [math.exp(x) for x in ap["log_pi_x"]]
    pv = [math.exp(x) for x in ap["log_pi_v"]]
    kx, kv = ap["kappa_x"], ap["kappa_v"]
    ref_f = ap.get("friction_velocity", "belief") == "reference"
    x = list(map(float, ap["init_mu_x"]))
    v = list(map(float, ap["init_mu_v"]))
    th_, dth_ = d["theta"], d["dtheta"]
    r0_, r1_, r2_ = d["theta_d"], d["dtheta_d"], d["ddtheta_d"]
    n = len(th_)
    V0 = np.empty(n)
    X1 = np.empty(n)
    fpar = f
    for k in range(n):
        V0[k] = v[0]
        X1[k] = x[1]
        th, dth, r0, r1, r2 = th_[k], dth_[k], r0_[k], r1_[k], r2_[k]
        G, Gp = mgc * math.sin(x[0]), mgc * math.cos(x[0])
        vf = r1 if ref_f else x[1]
        F = fric_scalar(vf, fpar)
        if ref_f:
            Fp = 0.0
        else:
            a_ = abs(x[1])
            Fp = fpar.get("scale", 1.0) * (fpar["k_v"] - 2 * (fpar["tau_s"] - fpar["tau_c"]) * a_ / fpar["v_s"] ** 2
                                          * math.exp(-(a_ / fpar["v_s"]) ** 2))
        fg = (v[0] - G - F) / M
        eta = M * (r2 + Kd * (r1 - x[1]) + Kp * (r0 - x[0])) + G + F
        es0, es1, es2 = th - x[0], dth - x[1], -x[2]
        ex1, ex2 = x[2] - fg, (Gp * x[1] + Fp * x[2] - v[1]) / M
        ev0, ev1, ev2 = eta - v[0], -v[1], -v[2]
        gx0 = (Gp / M) * px[1] * ex1 - ps[0] * es0 + (-M * Kp + Gp) * pv[0] * ev0
        gx1 = (Fp / M) * px[1] * ex1 + (Gp / M) * px[2] * ex2 - ps[1] * es1 + (-M * Kd + Fp) * pv[0] * ev0
        gx2 = px[1] * ex1 + (Fp / M) * px[2] * ex2 - ps[2] * es2
        gv0 = -(1 / M) * px[1] * ex1 - pv[0] * ev0
        gv1 = -(1 / M) * px[2] * ex2 - pv[1] * ev1
        gv2 = -pv[2] * ev2
        x = [x[0] + dt * (x[1] - kx * gx0), x[1] + dt * (x[2] - kx * gx1), x[2] + dt * (-kx * gx2)]
        v = [v[0] + dt * (v[1] - kv * gv0), v[1] + dt * (v[2] - kv * gv1), v[2] + dt * (-kv * gv2)]
    return V0, X1


def fric_scalar(v, f):
    a = abs(v)
    mag = f["tau_c"] + (f["tau_s"] - f["tau_c"]) * math.exp(-(a / f["v_s"]) ** 2) + f["k_v"] * a
    if f.get("shape", "tanh") == "ramp":
        sw = math.copysign(min(max((a - f["v0"]) / (f["v1"] - f["v0"]), 0.0), 1.0), v) if a > 0 else 0.0
    else:
        sw = math.tanh(v / f["eps"])
    return f.get("scale", 1.0) * mag * sw


# ------------------------------------------------------------------ one trial
def windows(p, t, traj):
    if traj == "sine":
        s = p["reference"]["sine"]
        return (t >= (s["eval_cycles"][0] - 1) * s["period"]) & (t < s["eval_cycles"][1] * s["period"])
    if traj == "step":
        s = p["reference"]["step"]
        return (t >= s["hold_before"]) & (t < s["hold_before"] + s["eval_window"])
    if traj == "hold":
        return (t >= 3.0) & (t < 28.0)
    return np.ones_like(t, dtype=bool)


def analyse(folder, info):
    p, meta, d = load(folder)
    dt = 1.0 / p["rig"]["control_hz"]
    m = p["model"]
    M = m["m1"] * m["L"] ** 2 / 3
    mgc = m["m1"] * m["g"] * m["c"]
    t, th, thd = d["t"], d["theta"], d["theta_d"]
    e = thd - th
    traj = info["traj"]
    w = windows(p, t, traj)
    dthf = lp(d["dtheta"])
    ddth = np.gradient(dthf, t)
    r = dict(info)
    r["completed"] = bool(meta["result"]["completed"])
    r["sensor_zero"] = float(meta["sensor_zero"])
    r["sat_ticks"] = int(meta["result"]["sat_ticks"])
    r["missed_replies"] = int(np.sum(np.diff(d["motor_count"]) == 0))
    r["missed_in_window"] = int(np.sum((np.diff(d["motor_count"]) == 0) & w[1:]))
    r["max_tau"] = float(np.max(np.abs(d["tau_motor"])))
    r["hf_tau"] = float(np.std(hp(d["tau_motor"])[w]))
    rn = meta.get("rest_noise", {})
    r["rest_theta_std"], r["rest_dtheta_std"], r["rest_sensor_std"] = (
        float(rn.get("theta_std", np.nan)), float(rn.get("dtheta_std", np.nan)), float(rn.get("sensor_std", np.nan)))

    # ---- tracking
    if traj == "sine":
        r["rmse"] = rms(e[w])
        r["vel_rmse"] = rms((d["dtheta_d"] - dthf)[w])
        r["max_e"] = float(np.max(np.abs(e[w])))
    elif traj == "step":
        s = p["reference"]["step"]
        A, T, t0 = s["amplitude"], s["eval_window"], s["hold_before"]
        tt = t[w] - t0
        thf = lp(th)[w]
        ew = e[w]
        i5 = np.argmax(thf >= 0.05 * A) if (thf >= 0.05 * A).any() else None
        i95 = np.argmax(thf >= 0.95 * A) if (thf >= 0.95 * A).any() else None
        r["t_r"] = float(tt[i95] - tt[i5]) if (i5 is not None and i95 is not None) else np.nan
        out = np.where(np.abs(ew) > 0.02 * A)[0]
        r["t_s"] = 0.0 if len(out) == 0 else (float(tt[out[-1] + 1]) if out[-1] + 1 < len(tt) else np.nan)
        r["e_ss"] = float(np.mean(np.abs(ew[tt >= T - 0.5])))
        r["iae"] = float(np.sum(np.abs(ew)) * dt)
        r["overshoot"] = max(0.0, float(np.max(th[w]) / A - 1.0)) * 100
        r["peak_vel"] = float(np.max(np.abs(dthf[w])))
    elif traj == "hold":  # E4
        r["e_dist_step_max"] = float(np.max(np.abs(e[(t >= 5) & (t < 10)])))
        r["e_dist_step_end"] = float(np.mean(np.abs(e[(t >= 9) & (t < 10)])))
        r["e_dist_sine_rms"] = rms(e[(t >= 15) & (t < 25)])

    # ---- torques: measured, reference, estimates
    if info["ctrl"] not in ("C1", "C3", "C4"):
        return r
    tau_meas = -(d["sensor_raw"] - r["sensor_zero"])
    G = mgc * np.sin(th)
    ref = lp(tau_meas - G) - M * ddth
    dinj = d["d_inj"]
    target = ref - dinj  # = ref outside E4
    estN = replay_ndob(p, d, dt)
    muv, mux1 = replay_aif_belief(p, d, dt)
    estA = d["tau_ctrl"] - muv
    if info["ctrl"] == "C3":
        r["replay_check_N"] = float(np.max(np.abs(estN - d["tau_hat_d"])))
    if info["ctrl"] == "C4":
        r["replay_check_A"] = float(np.max(np.abs((d["tau_ctrl"] - d["mu_v0"]) - estA)))
    for tag, est in (("N", estN), ("A", estA), ("Acorr", estA - M * ddth)):
        ef = lp(est)
        r[f"est_rmse_{tag}"] = rms((ef - target)[w])
        r[f"est_bias_{tag}"] = float(np.mean((ef - target)[w]))
        r[f"est_corr_{tag}"] = float(np.corrcoef(ef[w], target[w])[0, 1]) if np.std(target[w]) > 0 else np.nan
    r["ref_rms"] = rms(target[w])
    # (R2) the quantity the estimators target, from the logged command and encoder (offline, zero phase):
    # tau_d = tau_ctrl - M_hat theta'' - G_hat(theta) - F_hat(theta_d'); contains -d_inj in E4.
    # R2 - (R1 target) = LP[tau_motor - tau_meas - F_hat] = actuator friction model error + rotor inertia term.
    tdR2 = lp(d["tau_ctrl"] - G - friction(d["dtheta_d"], p["friction"])) - M * ddth
    r["act_side_rms"] = rms((tdR2 - target)[w])
    for tag, est in (("N", estN), ("A", estA), ("Acorr", estA - M * ddth)):
        ef = lp(est)
        r[f"est2_rmse_{tag}"] = rms((ef - tdR2)[w])
        r[f"est2_bias_{tag}"] = float(np.mean((ef - tdR2)[w]))
    r["ref_mean"] = float(np.mean(target[w]))
    # (R3) friction-neutral command-side residual: everything the rigid nominal model does not explain,
    # r = tau_ctrl - M_hat theta'' - G_hat(theta) (friction + disturbance; contains -d_inj in E4), against
    # each estimator's estimate of the same quantity = its tau_hat_d plus its own friction term
    # (NDOB: F(theta_d'), as implemented; AIF: F(mu_x') of its belief). Neither estimator's friction
    # argument is favoured. For the AIF this error is exactly E1 + E2 + E3 of (24) with F(theta') -> own.
    r3 = lp(d["tau_ctrl"] - G) - M * ddth
    fa = p["aif"].get("friction_velocity", "belief")
    FN = friction(d["dtheta_d"], p["friction"])
    FA = friction(d["dtheta_d"] if fa == "reference" else mux1, p["friction"])
    for tag, est in (("N", estN + FN), ("A", estA + FA), ("Acorr", estA + FA - M * ddth)):
        ef = lp(est)
        r[f"est3_rmse_{tag}"] = rms((ef - r3)[w])
        r[f"est3_bias_{tag}"] = float(np.mean((ef - r3)[w]))
    r["r3_rms"] = rms(r3[w])
    if traj == "step":  # at rest at the top (last 0.5 s of the window)
        s = p["reference"]["step"]
        k = (t >= s["hold_before"] + s["eval_window"] - 0.5) & (t < s["hold_before"] + s["eval_window"])
        r["ref_rest"] = float(np.mean(ref[k]))
        r["estN_rest"] = float(np.mean(lp(estN)[k]))
        r["estA_rest"] = float(np.mean(lp(estA)[k]))
        r["tdR2_rest"] = float(np.mean(tdR2[k]))
    if traj == "hold":  # E4: response of the estimates to the injected step (5-10 s)
        b = (t >= 4.0) & (t < 5.0)
        for tag, est in (("N", estN), ("A", estA)):
            ef = lp(est)
            dlt = ef - np.mean(ef[b])
            k = (t >= 5.0) & (t < 10.0)
            # time to reach 63 % of the injected step (-1 N*m in the tau_d convention)
            reach = np.where(dlt[k] <= -0.63 * np.max(np.abs(dinj)))[0]
            r[f"inj_t63_{tag}"] = float(t[k][reach[0]] - 5.0) if len(reach) else np.nan
            r[f"inj_final_{tag}"] = float(np.mean(dlt[(t >= 9.0) & (t < 10.0)]))
            r[f"inj_rmse_{tag}"] = rms((ef - target)[(t >= 5.0) & (t < 25.0)])
            r[f"inj2_rmse_{tag}"] = rms((ef - tdR2)[(t >= 5.0) & (t < 25.0)])
            ef3 = lp(est + (FN if tag == "N" else FA))
            r[f"inj3_rmse_{tag}"] = rms((ef3 - r3)[(t >= 5.0) & (t < 25.0)])

    # ---- command vs measured torque, friction model error (moving samples)
    cm = lp(d["tau_motor"] - tau_meas)
    r["cmd_minus_meas_rms"] = rms(cm[w])
    mv = w & (np.abs(dthf) > 0.05)
    if mv.any():
        pos, neg = mv & (dthf > 0), mv & (dthf < 0)
        r["cmd_minus_meas_pos"] = float(np.mean(cm[pos])) if pos.any() else np.nan
        r["cmd_minus_meas_neg"] = float(np.mean(cm[neg])) if neg.any() else np.nan
        fe = cm - lp(friction(d["dtheta"], p["friction"]))
        r["fric_err_rms"] = rms(fe[mv])

    # ---- Eq. (24) terms for the AIF runs (logged beliefs, same tick)
    if info["ctrl"] == "C4":
        Fp = p["friction"]
        E1 = M * d["eps_x1"]
        E2 = -M * (d["mu_x2"] - ddth)
        E3 = -(mgc * np.sin(d["mu_x0"]) - G)
        E4 = -(friction(d["mu_x1"], Fp) - friction(d["dtheta"], Fp))
        lhs = (d["tau_ctrl"] - d["mu_v0"]) - (d["tau_ctrl"] - M * ddth - G - friction(d["dtheta"], Fp))
        r["eq24_check"] = float(np.max(np.abs(lhs - (E1 + E2 + E3 + E4))))
        for name, x in (("E1", E1), ("E2", E2), ("E3", E3), ("E4", E4)):
            r[f"eq24_{name}_rms"] = rms(x[w])
        r["Mhat_ddth_rms"] = rms((M * ddth)[w])
        r["belief_dev_max"] = float(np.max(np.abs(d["mu_x0"] - th)))
    return r


# ------------------------------------------------------------------ statistics
def hedges_g(x, y):
    nx, ny = len(x), len(y)
    sp = math.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / (nx + ny - 2))
    return (np.mean(x) - np.mean(y)) / sp * (1 - 3 / (4 * (nx + ny) - 9)) if sp > 0 else np.nan


def boot_ci(x, y, rng, n=10000):
    xs = rng.choice(x, (n, len(x))).mean(axis=1)
    ys = rng.choice(y, (n, len(y))).mean(axis=1)
    return np.percentile(xs - ys, [2.5, 97.5])


def holm(pv):
    pv = np.asarray(pv, float)
    order = np.argsort(pv)
    adj = np.empty_like(pv)
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, (len(pv) - i) * pv[k])
        adj[k] = min(1.0, run)
    return adj


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted(ROOT.glob("2026*/E*")):
        mm = NAME.match(f.name)
        if not mm or not (f / "meta.yaml").exists():
            continue
        exp, load_, ctrl, var, traj, rep = mm.groups()
        info = {"trial": f.name, "date": f.parent.name, "exp": exp, "load": load_, "ctrl": ctrl,
                "variant": var or "base", "traj": traj, "rep": int(rep)}
        if ctrl in ("ZERO", "PULSE"):
            continue
        rows.append(analyse(f, info))
        print(f"\r{len(rows)} trials", end="", flush=True)
    print()
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "trial_metrics.csv", index=False)

    # ---- E1 summary and statistics
    e1 = df[df.exp == "E1"]
    metrics = {"sine": ["rmse", "vel_rmse", "max_e", "hf_tau", "max_tau", "est_rmse_N", "est_rmse_A", "est_rmse_Acorr",
                        "est2_rmse_N", "est2_rmse_A", "est2_rmse_Acorr", "est3_rmse_N", "est3_rmse_A", "est3_rmse_Acorr",
                        "r3_rms", "act_side_rms", "ref_rms", "cmd_minus_meas_rms"],
               "step": ["t_r", "t_s", "e_ss", "iae", "overshoot", "peak_vel", "max_tau", "hf_tau",
                        "est_rmse_N", "est_rmse_A", "est_rmse_Acorr", "est2_rmse_N", "est2_rmse_A",
                        "est2_rmse_Acorr", "est3_rmse_N", "est3_rmse_A", "est3_rmse_Acorr", "r3_rms",
                        "act_side_rms", "ref_rms"]}
    summ = []
    for (ld, tr, c), g in e1.groupby(["load", "traj", "ctrl"]):
        for k in metrics[tr]:
            v = g[k].to_numpy(float)
            summ.append({"load": ld, "traj": tr, "ctrl": c, "metric": k, "n": int(np.sum(~np.isnan(v))),
                         "mean": np.nanmean(v) if np.any(~np.isnan(v)) else np.nan,
                         "sd": np.nanstd(v, ddof=1) if np.sum(~np.isnan(v)) > 1 else np.nan})
    pd.DataFrame(summ).to_csv(OUT / "E1_summary.csv", index=False)

    rng = np.random.default_rng(1)
    tests = []
    primary = {"sine": ["rmse", "vel_rmse", "hf_tau"], "step": ["e_ss", "iae", "t_r", "overshoot", "hf_tau"]}
    for (ld, tr), g in e1.groupby(["load", "traj"]):
        for k in primary[tr]:
            for a, b in (("C3", "C4"), ("C1", "C3"), ("C1", "C4")):
                x = g[g.ctrl == a][k].dropna().to_numpy(float)
                y = g[g.ctrl == b][k].dropna().to_numpy(float)
                if len(x) < 3 or len(y) < 3:
                    continue
                lo, hi = boot_ci(x, y, rng)
                tests.append({"load": ld, "traj": tr, "metric": k, "pair": f"{a}-{b}", "mean_a": x.mean(), "mean_b": y.mean(),
                              "diff": x.mean() - y.mean(), "ci_lo": lo, "ci_hi": hi, "hedges_g": hedges_g(x, y),
                              "p_welch": stats.ttest_ind(x, y, equal_var=False).pvalue,
                              "p_mwu": stats.mannwhitneyu(x, y, alternative="two-sided", method="exact").pvalue})
    tt = pd.DataFrame(tests)
    tt["p_welch_holm"] = holm(tt.p_welch)
    tt["p_mwu_holm"] = holm(tt.p_mwu)
    tt.to_csv(OUT / "E1_tests.csv", index=False)

    # ---- estimation: (a) own estimator on own runs (C3: NDOB, C4: AIF), unpaired;
    #                  (b) both estimators replayed on the same runs, paired
    est = []
    for (ld, tr), g in e1.groupby(["load", "traj"]):
        for ref_tag, pre in (("R1 sensor", "est_rmse"), ("R3 residual", "est3_rmse")):
            for atag in ("A", "Acorr"):
                x = g[g.ctrl == "C3"][f"{pre}_N"].to_numpy(float)
                y = g[g.ctrl == "C4"][f"{pre}_{atag}"].to_numpy(float)
                lo, hi = boot_ci(x, y, rng)
                est.append({"load": ld, "traj": tr, "reference": ref_tag, "comparison": f"own runs: NDOB(C3) - {atag}(C4)",
                            "family": "own", "mean_N": x.mean(), "mean_A": y.mean(), "diff": x.mean() - y.mean(),
                            "ci_lo": lo, "ci_hi": hi, "hedges_g": hedges_g(x, y), "n_N_lower": np.nan,
                            "p": stats.mannwhitneyu(x, y, alternative="two-sided", method="exact").pvalue,
                            "p_welch": stats.ttest_ind(x, y, equal_var=False).pvalue})
                for c in ("C1", "C3", "C4"):
                    gx = g[g.ctrl == c]
                    x, y = gx[f"{pre}_N"].to_numpy(float), gx[f"{pre}_{atag}"].to_numpy(float)
                    dd = x - y
                    lo, hi = boot_ci(dd, np.zeros(1), rng)
                    # paired: n = 10 runs; the exact Wilcoxon cannot go below p = 2/2^10 = 0.002, so the paired t
                    # is the primary test (Holm within the family) and the sign count is reported with it
                    est.append({"load": ld, "traj": tr, "reference": ref_tag, "comparison": f"same {c} runs: NDOB - {atag}",
                                "family": "same", "mean_N": x.mean(), "mean_A": y.mean(), "diff": dd.mean(),
                                "ci_lo": lo, "ci_hi": hi, "hedges_g": np.nan, "n_N_lower": int(np.sum(dd < 0)),
                                "p": stats.wilcoxon(x, y).pvalue, "p_welch": stats.ttest_rel(x, y).pvalue})
    et = pd.DataFrame(est)
    # Holm within each family: own runs (Mann-Whitney exact, Welch), same runs (paired t; Wilcoxon raw p kept)
    et["p_holm"] = np.nan
    et["p_t_holm"] = np.nan
    for fam, k in et.groupby("family").groups.items():
        et.loc[k, "p_t_holm"] = holm(et.loc[k, "p_welch"])
        if fam == "own":
            et.loc[k, "p_holm"] = holm(et.loc[k, "p"])
    et = et.rename(columns={"p_welch": "p_t"})
    et.to_csv(OUT / "E1_estimation_tests.csv", index=False)

    # ---- order effects: Spearman of the primary metric against the repetition
    order = []
    for (ld, tr, c), g in e1.groupby(["load", "traj", "ctrl"]):
        for k in (["rmse"] if tr == "sine" else ["e_ss", "iae"]):
            v = g[["rep", k]].dropna()
            if len(v) >= 5 and v[k].std() > 0:
                rho, pval = stats.spearmanr(v.rep, v[k])
                order.append({"load": ld, "traj": tr, "ctrl": c, "metric": k, "rho": rho, "p": pval})
    pd.DataFrame(order).to_csv(OUT / "E1_order_effects.csv", index=False)

    # ---- variants (E0-d, E2, E3) and E4
    var = df[df.exp.isin(["E0d", "E2", "E3"])]
    vs = var.groupby(["exp", "load", "ctrl", "variant", "traj"]).agg(
        n=("rep", "count"), rmse=("rmse", "mean"), rmse_sd=("rmse", "std"), e_ss=("e_ss", "mean"),
        t_r=("t_r", "mean"), overshoot=("overshoot", "mean"), hf=("hf_tau", "mean"), hf_sd=("hf_tau", "std"),
        estN=("est_rmse_N", "mean"), estA=("est_rmse_A", "mean")).reset_index()
    vs.to_csv(OUT / "variants_summary.csv", index=False)
    e4 = df[df.exp == "E4"]
    cols = [c for c in e4.columns if c.startswith(("e_dist", "inj_", "hf_tau", "max_tau"))]
    e4.groupby("ctrl")[cols].agg(["mean", "std"]).to_csv(OUT / "E4_summary.csv")
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
