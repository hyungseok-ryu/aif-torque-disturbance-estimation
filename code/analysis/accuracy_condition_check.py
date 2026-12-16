#!/usr/bin/env python3
"""Derived condition for which estimate is more accurate (analysis code, outside the code hash; added 2026-12-15,
exploratory).

  cd code/analysis && python3 accuracy_condition_check.py
  -> data_r1/analysis/results/E_accuracy_condition.csv  (one row per E1/E4 trial of the NDOB and AIF runs and per
     observer gain X_inv; needs the raw logs)

Question: the boundary "|theta''| < 0.5 rad/s^2" was found in the data.
Can the condition under which the AIF read-out is more accurate than the NDOB be derived, and does the derived
condition predict the data, also for observer gains other than the one of the experiment?

Derivation. Signals as in estimation_conditions.py (each estimate with its own friction term, reference r_c, 6 Hz
zero-phase filter). With u = r_c - F^(theta_d') the disturbance that the NDOB filters and T = M^/X_inv its time constant:
  read-out   e_A = (a - mu_v + F^(mu_x')) - r_c  ~  M^ theta''          (identity; exact for the static residual)
  NDOB       e_N = (NDOB + F^(theta_d')) - r_c   =  -T d/dt(NDOB)       (first-order low-pass of u; exact)
                                                 ~  -T du/dt            (u slow against T)
  condition  read-out more accurate where  M^ |theta''| < T |du/dt|   <=>   |theta''| < |du/dt| / X_inv
Variant "x": the exact form of the NDOB error, T |d/dt(NDOB estimate)|, in place of T |du/dt|.

Test. The NDOB is replayed on every run with X_inv = 0.5, 1.0 (experiment), 1.5, 2.5 kg m^2/s; the read-out does not
depend on X_inv. Per trial the samples of the evaluation window are divided by the condition (in / out) and, for
comparison, by the fixed boundary 0.5 rad/s^2 (lo / hi); squared errors and counts are stored so that the RMSE of a
region is sqrt(sq/n) (regions with fewer than 50 samples are not counted). Also per trial: correlation and RMS of the
predicted against the actual errors, the share of samples for which the condition names the estimate with the smaller
absolute error, and the whole-trial prediction M^ rms(theta'') < T rms(du/dt).
E4: step phase 5-10 s and sinusoidal-injection phase 15-25 s as evaluation windows (rows exp = E4, traj = step/sine).
"""
import copy
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_all import FS, NAME, OUT, ROOT, friction, load, lp, replay_aif_belief, replay_ndob, windows

DT = 1.0 / FS
THR = 0.5
XS = (0.5, 1.0, 1.5, 2.5)
MIN_N = 50


def region(r, name, k, errs):
    r[f"{name}_n"] = int(k.sum())
    for tag, e in errs.items():
        r[f"{name}_sq_{tag}"] = float(np.sum(e[k] ** 2))


def one(path):
    f = Path(path)
    exp, ld, ctrl, var, traj, rep = NAME.match(f.name).groups()
    p, meta, d = load(f)
    m, fr = p["model"], p["friction"]
    M = m["m1"] * m["L"] ** 2 / 3
    t, th, tau = d["t"], d["theta"], d["tau_ctrl"]
    acc = np.gradient(lp(d["dtheta"]), t)
    rc = lp(tau - m["m1"] * m["g"] * m["c"] * np.sin(th)) - M * acc
    fN = friction(d["dtheta_d"], fr)
    muv, mux1 = replay_aif_belief(p, d, DT)
    eA = lp(tau - muv + friction(mux1, fr)) - rc
    pA = M * acc                                   # predicted read-out error = error of the static residual
    du = np.gradient(rc - lp(fN), t)
    if exp == "E1":
        wins = ((traj, windows(p, t, traj)),)
    else:
        wins = (("step", (t >= 5.0) & (t < 10.0)), ("sine", (t >= 15.0) & (t < 25.0)))
    rows = []
    for X in XS:
        q = copy.deepcopy(p)
        q["ndob"]["X_inv"] = X
        n0 = replay_ndob(q, d, DT)
        eN = lp(n0 + fN) - rc
        T = M / X
        pN = -T * du                               # predicted NDOB error, first order
        pNx = -T * np.gradient(lp(n0), t)          # predicted NDOB error, exact form
        crit = np.abs(pA) < np.abs(pN)
        critx = np.abs(pA) < np.abs(pNx)
        actual = np.abs(eA) < np.abs(eN)
        errs = {"N": eN, "A": eA, "Q": pA}
        for name, w in wins:
            r = {"trial": f.name, "exp": exp, "load": ld, "run": ctrl, "traj": name, "X_inv": X, "n": int(w.sum()),
                 "whole_N": float(np.sqrt(np.mean(eN[w] ** 2))), "whole_A": float(np.sqrt(np.mean(eA[w] ** 2))),
                 "whole_Q": float(np.sqrt(np.mean(pA[w] ** 2))),
                 "pred_N": float(np.sqrt(np.mean(pN[w] ** 2))), "pred_Nx": float(np.sqrt(np.mean(pNx[w] ** 2))),
                 "corr_N": float(np.corrcoef(eN[w], pN[w])[0, 1]), "corr_Nx": float(np.corrcoef(eN[w], pNx[w])[0, 1]),
                 "corr_A": float(np.corrcoef(eA[w], pA[w])[0, 1]),
                 "rms_du": float(np.sqrt(np.mean(du[w] ** 2))), "rms_acc": float(np.sqrt(np.mean(acc[w] ** 2))),
                 "agree": float((crit == actual)[w].mean()), "agree_x": float((critx == actual)[w].mean())}
            region(r, "in", w & crit, errs)
            region(r, "out", w & ~crit, errs)
            region(r, "inx", w & critx, errs)
            region(r, "outx", w & ~critx, errs)
            region(r, "lo", w & (np.abs(acc) < THR), errs)
            region(r, "hi", w & (np.abs(acc) >= THR), errs)
            rows.append(r)
    return rows


def count(df, reg, a, b):
    """Trials (with at least MIN_N samples in the region) in which estimate a has the lower RMSE than b there."""
    k = df[f"{reg}_n"] >= MIN_N
    return int((df.loc[k, f"{reg}_sq_{a}"] < df.loc[k, f"{reg}_sq_{b}"]).sum()), int(k.sum())


def main():
    jobs = []
    for f in sorted(ROOT.glob("2026*/E[14]_*")):
        mm = NAME.match(f.name)
        if mm and mm.group(3) in ("C3", "C4") and not mm.group(4):
            jobs.append(str(f))
    with Pool() as pool:
        df = pd.DataFrame([r for rr in pool.map(one, jobs, chunksize=2) for r in rr])
    df.to_csv(OUT / "E_accuracy_condition.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    e1 = df[df.exp == "E1"]
    ee = pd.read_csv(OUT / "E_estimators.csv").set_index("trial")
    x1 = e1[e1.X_inv == 1.0]
    chk = ee.loc[x1.trial]
    print("check against E_estimators.csv at X_inv = 1.0 (max relative difference): rmse_N %.1e, rmse_A %.1e" % (
        np.max(np.abs(x1.whole_N.values / chk.rmse_N.values - 1)),
        np.max(np.abs(x1.whole_A.values / chk.rmse_A.values - 1))))
    print("\nE1: trials in which the named estimate has the lower RMSE in the region / trials with the region")
    print("  X_inv | condition: inside read-out, outside NDOB | exact form: inside, outside | fixed 0.5: below "
          "read-out, above NDOB | static residual inside (cond.), below 0.5 | whole trial predicted correctly")
    for X in XS:
        q = e1[e1.X_inv == X]
        pred = q.whole_Q < q.pred_N
        act = q.whole_A < q.whole_N
        s = [count(q, "in", "A", "N"), count(q, "out", "N", "A"), count(q, "inx", "A", "N"), count(q, "outx", "N", "A"),
             count(q, "lo", "A", "N"), count(q, "hi", "N", "A"), count(q, "in", "Q", "N"), count(q, "lo", "Q", "N")]
        print(f"  {X:4.1f}  | " + " ".join(f"{a:3d}/{b:<3d}" for a, b in s) +
              f" | {int((pred == act).sum())}/{len(q)} (read-out better: predicted {int(pred.sum())}, actual "
              f"{int(act.sum())}) | sample agreement {q.agree.mean():.2f} (exact form {q.agree_x.mean():.2f}), "
              f"share inside {(q.in_n / q.n).mean():.2f}")
    for X in XS:
        q = e1[e1.X_inv == X].copy()
        for reg in ("in", "out", "lo", "hi"):
            for tag in ("N", "A"):
                q[f"{reg}_{tag}"] = np.sqrt(q[f"{reg}_sq_{tag}"] / q[f"{reg}_n"].where(q[f"{reg}_n"] >= MIN_N))
        q["share_in"] = q.in_n / q.n
        q["bound"] = q.rms_du / X                      # rms(du/dt) / X_inv [rad/s^2]
        q["ratio_pred_N"] = q.pred_N / q.whole_N
        q["ratio_pred_Nx"] = q.pred_Nx / q.whole_N
        g = q.groupby(["run", "traj", "load"])
        s = g[["corr_A", "corr_N", "corr_Nx", "ratio_pred_N", "ratio_pred_Nx", "share_in", "agree", "bound",
               "rms_acc"]].mean().round(2)
        s2 = (g[["whole_N", "whole_A", "pred_N", "in_N", "in_A", "out_N", "out_A"]].mean() * 1e3).round(1)
        for reg, a, b in (("in", "A", "N"), ("out", "N", "A"), ("lo", "A", "N"), ("hi", "N", "A")):
            k = q[f"{reg}_n"] >= MIN_N
            s2[f"{reg} {a}<{b}"] = (q[f"{reg}_sq_{a}"] < q[f"{reg}_sq_{b}"]).where(k).groupby(
                [q.run, q.traj, q.load]).sum().astype(int)
        print(f"\n===== X_inv = {X} kg m^2/s (time constant {1e3 * q.pred_N.iloc[0] / q.rms_du.iloc[0]:.1f} ms); "
              f"RMSE in 1e-3 N m, mean of 10 trials")
        print(s.join(s2).to_string())
    e4 = df[df.exp == "E4"]
    print("\nE4 (phase as window): whole-phase prediction and actual ranking")
    for X in XS:
        q = e4[e4.X_inv == X]
        pred = q.whole_Q < q.pred_N
        act = q.whole_A < q.whole_N
        print(f"  X_inv {X:3.1f}: predicted correctly {int((pred == act).sum())}/{len(q)} (read-out better: predicted "
              f"{int(pred.sum())}, actual {int(act.sum())}); inside read-out {count(q, 'in', 'A', 'N')}, outside NDOB "
              f"{count(q, 'out', 'N', 'A')}; sample agreement {q.agree.mean():.2f}")


if __name__ == "__main__":
    main()
