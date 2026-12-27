#!/usr/bin/env python3
"""Checks of the references and of the observed bounds (analysis code, outside the code hash; added 2026-12-27,
exploratory; for the Supplementary Information and the replies to R2-3, R3-3, R3-8 and R4-5).

  cd code/analysis && python3 reference_checks.py      (needs the raw logs data_r1/2026*/; under a minute)

(1) Sensor-side reference r_s with re-identified friction. The friction model is scaled by the factor that fits
    lp(tau - tau_meas) of the 30 sinusoidal E1 runs without payload (least squares, |velocity| > 0.05 rad/s); the NDOB
    and the AIF beliefs are replayed with the scaled model and compared with r_s as in Table 2 (whole trial).
    -> E1_friction_refit.csv (the fit), E1_sensor_refit.csv (one row per trial)
(2) Command-side residual r_c with other settings of the reference: cutoff of the zero-phase filter 4 and 10 Hz instead
    of 6 Hz, and the identified inertia 0.047 kg m^2 (link and rotor) in place of the nominal inertia in r_c. The
    estimates themselves are unchanged; low-acceleration samples and condition (15) as in the manuscript, evaluated with
    the signals of each setting. -> E1_reference_settings.csv (one row per trial and setting)
(3) Observed size of the velocity-belief error mu_x' - theta' (logged belief, logged velocity) and of the residual w of
    the tracking identity, w = e'' + K_d e' + K_p e with e'' and e' from the 6 Hz filtered velocity, in the runs of the
    AIF-based controller (E1, evaluation window). -> E1_observed_bounds.csv
(4) Friction level per payload block: mean of lp(tau - tau_meas) along the direction of motion (speeds above 0.15 rad/s)
    and mean driver temperature in the sinusoidal runs. -> E1_friction_level.csv
"""
import copy
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

from analyze_all import NAME, OUT, ROOT, friction, load, lp, replay_aif_belief, replay_ndob, rms, windows

FS, THR = 500.0, 0.5
M_IDENT = 0.047                                # identified inertia of link and rotor (Table 1) [kg m^2]
SETTINGS = {"fc6": (6.0, None), "fc4": (4.0, None), "fc10": (10.0, None), "M0.047": (6.0, M_IDENT)}


def lpc(x, fc):
    b, a = butter(4, fc / (FS / 2))
    return filtfilt(b, a, x)


def fit_rows(f):
    p, meta, d = load(f)
    w = windows(p, d["t"], "sine")
    v = lp(d["dtheta"])
    y = lp(d["tau_motor"] + (d["sensor_raw"] - float(meta["sensor_zero"])))
    k = w & (np.abs(v) > 0.05)
    return friction(v[k], p["friction"]), y[k]


def one(args):
    f, scale = args
    ld, ctrl, traj, rep = [NAME.match(f.name).groups()[i] for i in (1, 2, 4, 5)]
    p, meta, d = load(f)
    m, fr = p["model"], p["friction"]
    M = m["m1"] * m["L"] ** 2 / 3
    dt = 1.0 / p["rig"]["control_hz"]
    t, tau = d["t"], d["tau_ctrl"]
    G = m["m1"] * m["g"] * m["c"] * np.sin(d["theta"])
    w = windows(p, t, traj)
    key = {"trial": f.name, "run": ctrl, "traj": traj, "load": ld, "rep": int(rep)}
    tau_meas = -(d["sensor_raw"] - float(meta["sensor_zero"]))
    acc = np.gradient(lp(d["dtheta"]), t)
    rs = lp(tau_meas - G) - M * acc
    r1 = dict(key)
    est = {}
    for tag, s in (("model", 1.0), ("refit", scale)):
        q = copy.deepcopy(p)
        q["friction"]["scale"] = s
        n = replay_ndob(q, d, dt)
        muv, mux1 = replay_aif_belief(q, d, dt)
        r1[f"N_{tag}"], r1[f"A_{tag}"] = rms((lp(n) - rs)[w]), rms((lp(tau - muv) - rs)[w])
        if s == 1.0:
            est = {"N": n + friction(d["dtheta_d"], fr), "A": tau - muv + friction(mux1, fr)}
            n_raw = n
    r2 = []
    for name, (fc, Mr) in SETTINGS.items():
        a = np.gradient(lpc(d["dtheta"], fc), t)
        rc = lpc(tau - G, fc) - (Mr or M) * a
        lo = w & (np.abs(a) < THR)
        c = p["ndob"]["X_inv"] * np.abs(a) < np.abs(np.gradient(lpc(n_raw, fc), t))      # condition (15), sample by sample
        e = {k: lpc(x, fc) - rc for k, x in est.items()}
        zones = (("whole", w), ("low", lo), ("in", w & c), ("out", w & ~c))
        r2.append({**key, "setting": name, **{f"{z}_{k}": rms(e[k][s]) for k in e for z, s in zones}})
    r3 = None
    if ctrl == "C4":
        th_d, dth_d = d["theta_d"], d["dtheta_d"]
        ddth_d = d["ddtheta_d"] if "ddtheta_d" in d else np.gradient(dth_d, t)
        kp, kd = p["gains"]["Kp"], p["gains"]["Kd"]
        ww = (ddth_d - acc) + kd * (dth_d - lp(d["dtheta"])) + kp * (th_d - d["theta"])
        r3 = {**key, "max_abs_d1": float(np.max(np.abs((d["mu_x1"] - d["dtheta"])[w]))),
              "rms_d1": rms((d["mu_x1"] - d["dtheta"])[w]), "max_abs_d0": float(np.max(np.abs((d["mu_x0"] - d["theta"])[w]))),
              "max_abs_w": float(np.max(np.abs(ww[w]))), "rms_w": rms(ww[w])}
    r4 = None
    if traj == "sine":
        v = lp(d["dtheta"]); k = w & (np.abs(v) > 0.15)
        r4 = {**key, "fric_level": float(np.mean(lp(d["tau_motor"] - tau_meas)[k] * np.sign(v[k]))),
              "temp_c": float(np.mean(d["temp_c"][w]))}
    return r1, r2, r3, r4


def main():
    e1 = [f for f in sorted(ROOT.glob("2026*/E1_*")) if NAME.match(f.name) and not NAME.match(f.name).group(4)]
    F, y = map(np.concatenate, zip(*[fit_rows(f) for f in e1 if "_L0_" in f.name and "_sine_" in f.name]))
    s = float(F @ y / (F @ F))
    pd.DataFrame([{"scale": s, "n_samples": len(y), "rms_model": rms(y - F), "rms_refit": rms(y - s * F)}]).to_csv(
        OUT / "E1_friction_refit.csv", index=False)
    print(f"friction scale {s:.3f}, remaining difference {rms(y - F):.3f} -> {rms(y - s * F):.3f} N m")
    with Pool(8) as pool:
        res = pool.map(one, [(f, s) for f in e1 if "_C1_" not in f.name], chunksize=2)
    a = pd.DataFrame([r[0] for r in res]); b = pd.DataFrame([x for r in res for x in r[1]])
    c = pd.DataFrame([r[2] for r in res if r[2]])
    a.to_csv(OUT / "E1_sensor_refit.csv", index=False); b.to_csv(OUT / "E1_reference_settings.csv", index=False)
    c.to_csv(OUT / "E1_observed_bounds.csv", index=False)
    fl = pd.DataFrame([r[3] for r in res if r[3]]); fl.to_csv(OUT / "E1_friction_level.csv", index=False)
    print(fl.groupby("load")[["fric_level", "temp_c"]].agg(["mean", "min", "max"]).round(3).to_string())
    k = ["run", "traj", "load"]
    pd.set_option("display.width", 200)
    g = a.groupby(k)[["N_model", "A_model", "N_refit", "A_refit"]].mean() * 1e3
    for z in ("model", "refit"):
        g[f"A<N_{z}"] = a.assign(q=a[f"A_{z}"] < a[f"N_{z}"]).groupby(k).q.sum()
    print(g.round(1).to_string())
    for n, x in b.groupby("setting", sort=False):
        q = x.groupby(k)[["whole_N", "whole_A", "low_N", "low_A"]].mean() * 1e3
        q["whole A<N"] = x.assign(q=x.whole_A < x.whole_N).groupby(k).q.sum()
        q["low A<N"] = x.assign(q=x.low_A < x.low_N).groupby(k).q.sum()
        print(n, f"low: {int((x.low_A < x.low_N).sum())}/{len(x)}, ratio {(q.low_N / q.low_A).min():.2f}-{(q.low_N / q.low_A).max():.2f}")
        print(q.round(1).to_string())
        print("  condition: inside, read-out more accurate", int((x.in_A < x.in_N).sum()), "/", len(x),
              "; outside, NDOB more accurate", int((x.out_N < x.out_A).sum()), "/", len(x))
    print(c.groupby(["traj", "load"])[["max_abs_d0", "max_abs_d1", "rms_d1", "max_abs_w", "rms_w"]].agg(["min", "max"]).round(3).to_string())


if __name__ == "__main__":
    main()
