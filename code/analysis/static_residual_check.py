"""Static-residual control (analysis code, outside the code hash; added 2026-12-10, exploratory).

Control estimator with no inference, no filter and no parameter: the static residual of the command,
Q = tau - G^(theta) - F^(theta'). With its own friction term added (as for every estimate against r_c), its error
against r_c = lp(tau - G^(theta)) - M^ theta'' is exactly M^ theta''. Compared with the NDOB (N) and the AIF read-out
a - mu_v (A) on the same runs, with the estimates, evaluation windows and 6 Hz filter of estimation_conditions.py.
Low acceleration: samples of the window with |theta''| < 0.5 rad/s^2 pooled per trial (paper_table2.py pools the two
lowest bins of estimation_conditions.py, which drops a bin with fewer than 50 samples, so its step values differ
slightly).
-> data_r1/analysis/results/E_static_residual.csv (one row per E1/E4 trial of the NDOB and AIF runs; whole_*, low_sq_*
   and low_n for E1; step_* and sine_* phase RMSE for E4). Needs the raw logs."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from analyze_all import NAME, OUT, ROOT, load, windows
from estimation_conditions import estimates

rows = []
for f in sorted(ROOT.glob("2026*/E[14]_*")):
    mm = NAME.match(f.name)
    if not mm:
        continue
    exp, ld, ctrl, var, traj, rep = mm.groups()
    if ctrl not in ("C3", "C4") or var:
        continue
    p, meta, d = load(f)
    t, vel, acc, r3, err, filt = estimates(p, d)
    m = p["model"]; M = m["m1"] * m["L"] ** 2 / 3
    err["Q"] = M * acc
    r = {"trial": f.name, "exp": exp, "load": ld, "run": ctrl, "traj": traj}
    if exp == "E1":
        w = windows(p, t, traj)
        lo = w & (np.abs(acc) < 0.5)
        for e in ("N", "A", "Q"):
            r[f"whole_{e}"] = float(np.sqrt(np.mean(err[e][w] ** 2)))
            r[f"low_sq_{e}"] = float(np.sum(err[e][lo] ** 2))
        r["low_n"] = int(lo.sum())
    else:
        for name, (a, b) in (("step", (5.0, 10.0)), ("sine", (15.0, 25.0))):
            k = (t >= a) & (t < b)
            for e in ("N", "A", "Q"):
                r[f"{name}_{e}"] = float(np.sqrt(np.mean(err[e][k] ** 2)))
    rows.append(r)
    print(f"\r{f.name:40s}", end="", flush=True)
print()
df = pd.DataFrame(rows)
df.to_csv(OUT / "E_static_residual.csv", index=False)
e1 = df[df.exp == "E1"].copy()
for e in ("N", "A", "Q"):
    e1[f"low_{e}"] = np.sqrt(e1[f"low_sq_{e}"] / e1.low_n)
pd.set_option("display.width", 250)
s = e1.groupby(["run", "traj", "load"])[["whole_N", "whole_A", "whole_Q", "low_N", "low_A", "low_Q"]].mean() * 1e3
s["low_Q<A"] = e1.assign(x=e1.low_Q < e1.low_A).groupby(["run", "traj", "load"]).x.sum()
s["low_Q<N"] = e1.assign(x=e1.low_Q < e1.low_N).groupby(["run", "traj", "load"]).x.sum()
s["whole_Q<A"] = e1.assign(x=e1.whole_Q < e1.whole_A).groupby(["run", "traj", "load"]).x.sum()
print("E1, values in 1e-3 N m (mean over 10 trials)")
print(s.round(1).to_string())
e4 = df[df.exp == "E4"]
print("E4 (1e-3 N m)")
print((e4.groupby("run")[[c for c in e4.columns if c.startswith(("step_", "sine_"))]].mean() * 1e3).round(1).to_string())
