#!/usr/bin/env python3
"""Terms of the estimation-error identity after the evaluation filter, and the errors against the lumped disturbance
itself (analysis code, outside the code hash; added 2026-12-27, exploratory; for the Results, the Supplementary
Information and the replies to R3-7 and R4-4).

  cd code/analysis && python3 identity_terms_check.py      (needs the raw logs data_r1/2026*/; under a minute)

analyze_all.py evaluates the terms of identity (14) with the logged beliefs and the unfiltered velocity (columns
eq24_*); only theta'' comes from the filtered velocity there. Here every term passes the 6 Hz evaluation filter, as the
compared estimates do, for the whole evaluation window and for the samples with |theta''| < 0.5 rad/s^2.

(1) Runs of the AIF-based controller (E1, logged beliefs): RMS of the four terms.  -> E1_identity_terms.csv
(2) Runs of the NDOB-based and of the AIF-based controller (E1, both estimators replayed): RMSE of the two estimates
    without their friction terms against tau_d = tau - M^ theta'' - G^(theta) - F^(theta'), F^ at the measured velocity.
    Unlike the comparison with r_c, the error then contains the difference between the friction model at the velocity
    each estimator uses (NDOB: reference velocity; AIF: belief) and at the measured velocity.  -> E1_error_tau_d.csv
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd

from analyze_all import NAME, OUT, ROOT, friction, load, lp, replay_aif_belief, replay_ndob, rms, windows

THR = 0.5


def one(f):
    ld, ctrl, traj, rep = [NAME.match(f.name).groups()[i] for i in (1, 2, 4, 5)]
    p, meta, d = load(f)
    m, fr = p["model"], p["friction"]
    M, dt, t = m["m1"] * m["L"] ** 2 / 3, 1.0 / p["rig"]["control_hz"], d["t"]
    mgc = m["m1"] * m["g"] * m["c"]
    acc = np.gradient(lp(d["dtheta"]), t)
    G, F = mgc * np.sin(d["theta"]), friction(d["dtheta"], fr)
    tau_d = lp(d["tau_ctrl"] - G - F) - M * acc
    w = windows(p, t, traj); lo = w & (np.abs(acc) < THR)
    key = {"trial": f.name, "run": ctrl, "traj": traj, "load": ld, "rep": int(rep)}
    muv, _ = replay_aif_belief(p, d, dt)
    e = {"N": lp(replay_ndob(p, d, dt)) - tau_d, "A": lp(d["tau_ctrl"] - muv) - tau_d}
    r2 = dict(key, **{f"{n}_{k}": rms(x[s]) for n, s in (("whole", w), ("low", lo)) for k, x in e.items()})
    r1 = None
    if ctrl == "C4":
        T = {"dyn": lp(M * d["eps_x1"]), "inertial": M * (acc - lp(d["mu_x2"])),
             "gravity": -lp(mgc * np.sin(d["mu_x0"]) - G), "friction": -lp(friction(d["mu_x1"], fr) - F)}
        chk = float(np.max(np.abs(lp(d["tau_ctrl"] - d["mu_v0"]) - tau_d - sum(T.values()))))
        r1 = dict(key, check=chk, **{f"{n}_{k}": rms(x[s]) for n, s in (("whole", w), ("low", lo)) for k, x in T.items()},
                  whole_Mddth=rms(M * acc[w]), low_Mddth=rms(M * acc[lo]))
    return r1, r2


def main():
    fs = [f for f in sorted(ROOT.glob("2026*/E1_*")) if (mm := NAME.match(f.name)) and mm.group(3) in ("C3", "C4") and not mm.group(4)]
    with Pool() as pool:
        out = pool.map(one, fs)
    a, b = pd.DataFrame([x for x, _ in out if x]), pd.DataFrame([y for _, y in out])
    a.to_csv(OUT / "E1_identity_terms.csv", index=False)
    b.to_csv(OUT / "E1_error_tau_d.csv", index=False)
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
    print(f"{len(a)} AIF runs, largest residual of the filtered identity {a.check.max():.1e} N m")
    c = [x for x in a if x.startswith(("whole_", "low_"))]
    print((a.groupby(["traj", "load"])[c].mean() * 1e3).round(1).to_string())
    print(f"inertial term / RMS of M^ theta'': whole {(a.whole_inertial / a.whole_Mddth).min():.4f}-{(a.whole_inertial / a.whole_Mddth).max():.4f}")
    g = (b.groupby(["run", "traj", "load"])[["whole_N", "whole_A", "low_N", "low_A"]].mean() * 1e3).round(1)
    for n in ("whole", "low"):
        g[f"{n}_Abetter"] = b.assign(x=b[f"{n}_A"] < b[f"{n}_N"]).groupby(["run", "traj", "load"]).x.sum()
    print(g.to_string()); print("low, all trials:", int((b.low_A < b.low_N).sum()), "of", len(b))


if __name__ == "__main__":
    main()
