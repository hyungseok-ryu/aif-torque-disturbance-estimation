#!/usr/bin/env python3
"""Causal comparison at matched noise (analysis code, outside the code hash; added 2026-12-15, exploratory).

  cd code/analysis && python3 matched_noise_check.py
  -> data_r1/analysis/results/E_matched_noise.csv  (one row per E1/E4 trial of the NDOB and AIF runs; needs the raw logs)

Question: the estimates are scored after a zero-phase 6 Hz filter, which
removes the noise of an estimate without delay. The AIF read-out a - mu_v contains the unfiltered command and is about
twice as noisy as the NDOB estimate on the NDOB runs. Does it stay more accurate at small accelerations, and how much
lag does it take, when it must first be filtered CAUSALLY down to the noise of the NDOB estimate?

Method. Estimates and reference as in estimation_conditions.py (each estimate with its own friction term, r_c, 6 Hz
zero-phase filter for scoring): N = NDOB + F^(theta_d'), A = a - mu_v + F^(mu_x'). Noise = standard deviation above
10 Hz in the evaluation window (hf_N, hf_A of analyze_estimation.py). Per trial the read-out passes through a causal
first-order low-pass filter whose time constant is found by bisection so that its noise equals that of N on the same run
(no filter if it is already quieter); the filtered read-out is then scored exactly as before.
  Am   first-order filter on A (the scored signal); time constant tau_ms
  Am2  variant: causal second-order Butterworth on A; cutoff fc2_hz
  Ap   variant: the first-order filter acts on the estimate itself, a - mu_v, until its noise equals that of the NDOB
       estimate without friction term (hf_A0 -> hf_N0); the friction term is added afterwards; time constant tau0_ms
  raw_*  scoring without the zero-phase filter on the estimates (the reference stays r_c), so the noise counts as error
Low acceleration: samples of the window with |theta''| < 0.5 rad/s^2 pooled per trial (low_sq_*, low_n), as in
static_residual_check.py. E4: noise matched over 5-25 s; gain and lag behind r_c at 0.5 Hz over 16-24 s and the phase
RMSE (step 5-10 s, sine 15-25 s), as in estimation_conditions.py.
"""
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, lfilter, lfilter_zi

from analyze_all import FS, NAME, OUT, ROOT, friction, hp, load, lp, replay_aif_belief, replay_ndob, windows
from estimation_conditions import amp

DT = 1.0 / FS
THR = 0.5


def lpf1(x, lam):
    """Causal first-order low-pass with pole lam [1/s] (exact discretization), started at x[0]."""
    a = 1.0 - math.exp(-lam * DT)
    return lfilter([a], [1.0, -(1.0 - a)], x, zi=[(1.0 - a) * x[0]])[0]


def lpf2(x, fc):
    """Causal second-order Butterworth low-pass with cutoff fc [Hz], started at x[0]."""
    b, a = butter(2, fc / (FS / 2))
    return lfilter(b, a, x, zi=lfilter_zi(b, a) * x[0])[0]


def match(x, target, w, filt, lo, hi):
    """Filter parameter for which the noise above 10 Hz of filt(x) in the window equals target (log bisection).
    Returns (nan, x) when x is already at or below the target."""
    if np.std(hp(x)[w]) <= target:
        return np.nan, x
    lo, hi = math.log(lo), math.log(hi)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if np.std(hp(filt(x, math.exp(mid)))[w]) > target:
            hi = mid
        else:
            lo = mid
    par = math.exp(0.5 * (lo + hi))
    return par, filt(x, par)


def one(path):
    f = Path(path)
    exp, ld, ctrl, var, traj, rep = NAME.match(f.name).groups()
    p, meta, d = load(f)
    m, fr = p["model"], p["friction"]
    M = m["m1"] * m["L"] ** 2 / 3
    t, th, tau = d["t"], d["theta"], d["tau_ctrl"]
    acc = np.gradient(lp(d["dtheta"]), t)
    rc = lp(tau - m["m1"] * m["g"] * m["c"] * np.sin(th)) - M * acc
    w = windows(p, t, traj) if exp == "E1" else (t >= 5.0) & (t < 25.0)
    lo = w & (np.abs(acc) < THR)

    n0 = replay_ndob(p, d, DT)
    muv, mux1 = replay_aif_belief(p, d, DT)
    a0 = tau - muv
    fN, fA = friction(d["dtheta_d"], fr), friction(mux1, fr)
    N, A = n0 + fN, a0 + fA
    r = {"trial": f.name, "exp": exp, "load": ld, "run": ctrl, "traj": traj}
    for tag, x in (("N", N), ("A", A), ("N0", n0), ("A0", a0)):
        r[f"hf_{tag}"] = float(np.std(hp(x)[w]))

    lam, Am = match(A, r["hf_N"], w, lpf1, 0.5, 5000.0)
    fc2, Am2 = match(A, r["hf_N"], w, lpf2, 0.2, 240.0)
    lam0, a0m = match(a0, r["hf_N0"], w, lpf1, 0.5, 5000.0)
    Ap = a0m + fA
    r.update(tau_ms=1e3 / lam, fc2_hz=fc2, tau0_ms=1e3 / lam0, hf_Am=float(np.std(hp(Am)[w])))
    est = (("N", N), ("A", A), ("Am", Am), ("Am2", Am2), ("Ap", Ap))
    err = {tag: lp(x) - rc for tag, x in est}
    raw = {tag: x - rc for tag, x in est[:3]}

    if exp == "E1":
        r["low_n"] = int(lo.sum())
        for tag, e in err.items():
            r[f"whole_{tag}"] = float(np.sqrt(np.mean(e[w] ** 2)))
            r[f"low_sq_{tag}"] = float(np.sum(e[lo] ** 2))
        for tag, e in raw.items():
            r[f"low_sq_raw_{tag}"] = float(np.sum(e[lo] ** 2))
    else:
        for name, (a, b) in (("step", (5.0, 10.0)), ("sine", (15.0, 25.0))):
            k = (t >= a) & (t < b)
            for tag, e in err.items():
                r[f"{name}_{tag}"] = float(np.sqrt(np.mean(e[k] ** 2)))
        k = (t >= 16.0) & (t < 24.0)        # four whole periods of the 0.5 Hz injection
        ar = amp(rc[k], t[k], 0.5)
        for tag, x in est:
            ae = amp(lp(x)[k], t[k], 0.5)
            r[f"gain_{tag}"] = abs(ae) / abs(ar)
            r[f"lag_ms_{tag}"] = -float(np.angle(ae / ar)) / (2 * math.pi * 0.5) * 1e3
    return r


def main():
    jobs = []
    for f in sorted(ROOT.glob("2026*/E[14]_*")):
        mm = NAME.match(f.name)
        if mm and mm.group(3) in ("C3", "C4") and not mm.group(4):
            jobs.append(str(f))
    with Pool() as pool:
        df = pd.DataFrame(pool.map(one, jobs, chunksize=2))
    df.to_csv(OUT / "E_matched_noise.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    ee = pd.read_csv(OUT / "E_estimators.csv").set_index("trial")
    e1 = df[df.exp == "E1"].copy()
    chk = ee.loc[e1.trial]
    print("check against E_estimators.csv (max relative difference): hf_N %.1e, hf_A %.1e, rmse_N %.1e, rmse_A %.1e" % (
        np.max(np.abs(e1.hf_N.values / chk.hf_N.values - 1)), np.max(np.abs(e1.hf_A.values / chk.hf_A.values - 1)),
        np.max(np.abs(e1.whole_N.values / chk.rmse_N.values - 1)),
        np.max(np.abs(e1.whole_A.values / chk.rmse_A.values - 1))))
    tags = ("N", "A", "Am", "Am2", "Ap")
    for tag in tags:
        e1[f"low_{tag}"] = np.sqrt(e1[f"low_sq_{tag}"] / e1.low_n)
    for tag in ("N", "A", "Am"):
        e1[f"low_raw_{tag}"] = np.sqrt(e1[f"low_sq_raw_{tag}"] / e1.low_n)
    g = e1.groupby(["run", "traj", "load"])
    s = g[["hf_N", "hf_A", "hf_Am", "low_N", "low_A", "low_Am", "low_Am2", "low_Ap", "whole_N", "whole_A",
           "whole_Am"]].mean() * 1e3
    s.insert(0, "filtered", g.tau_ms.count())
    s.insert(1, "tau_ms", g.tau_ms.mean())
    for tag in ("A", "Am", "Am2", "Ap"):
        s[f"{tag}<N"] = e1.assign(x=e1[f"low_{tag}"] < e1.low_N).groupby(["run", "traj", "load"]).x.sum()
    print("E1 (values in 1e-3 N m, mean of 10 trials; tau_ms = time constant of the causal first-order filter)")
    print(s.round(1).to_string())
    f = e1[e1.tau_ms.notna()]
    print(f"filter needed in {len(f)} of {len(e1)} trials ({f.groupby('run').size().to_dict()}); time constant "
          f"sinusoid {f[f.traj == 'sine'].tau_ms.min():.1f}-{f[f.traj == 'sine'].tau_ms.max():.1f} ms, step "
          f"{f[f.traj == 'step'].tau_ms.min():.1f}-{f[f.traj == 'step'].tau_ms.max():.1f} ms; second-order cutoff "
          f"{f.fc2_hz.min():.1f}-{f.fc2_hz.max():.1f} Hz")
    ratio = g.low_N.mean() / g.low_Am.mean()
    print(f"low acceleration at matched noise: read-out below NDOB in {(e1.low_Am < e1.low_N).sum()}/{len(e1)} trials, "
          f"ratio of the cell means {ratio.min():.2f}-{ratio.max():.2f} (unmatched "
          f"{(g.low_N.mean() / g.low_A.mean()).min():.2f}-{(g.low_N.mean() / g.low_A.mean()).max():.2f}); second-order "
          f"{(e1.low_Am2 < e1.low_N).sum()}/{len(e1)}; filter on a - mu_v {(e1.low_Ap < e1.low_N).sum()}/{len(e1)} "
          f"(needed in {int(e1.tau0_ms.notna().sum())} trials, {e1.tau0_ms.min():.1f}-{e1.tau0_ms.max():.1f} ms)")
    print(f"whole trial at matched noise: read-out below NDOB in {(e1.whole_Am < e1.whole_N).sum()}/{len(e1)} trials "
          f"(unmatched {(e1.whole_A < e1.whole_N).sum()}/{len(e1)})")
    raw = pd.DataFrame({"raw A<N": e1.assign(x=e1.low_raw_A < e1.low_raw_N).groupby("run").x.sum(),
                        "raw Am<N": e1.assign(x=e1.low_raw_Am < e1.low_raw_N).groupby("run").x.sum(),
                        "trials": e1.groupby("run").size()})
    print("low acceleration, scored without the zero-phase filter on the estimates (noise counts as error):")
    print(raw.to_string())
    e4 = df[df.exp == "E4"]
    cols = ["trial", "tau_ms", "tau0_ms", "fc2_hz"] + [f"lag_ms_{x}" for x in tags] + ["gain_Am"] + \
           [f"{ph}_{x}" for ph in ("step", "sine") for x in ("N", "A", "Am")]
    print("E4 (lag behind r_c at 0.5 Hz in ms; phase RMSE in N m)")
    print(e4[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
