"""Sensitivity of the estimator comparison to the friction model
(analysis code, outside the code hash; added 2026-12-16, exploratory; for the replies to R3-4 and R3-16).

The measured actuator friction was about 20 % below the friction model. Here the friction model is scaled by 0.8 and
by 1.2, the NDOB and the AIF beliefs are replayed on the logged E1 runs with the scaled model, and each estimate, with
its own (scaled) friction term, is compared with the command-side residual r_c exactly as in Table 2
(estimation_conditions.py): N = NDOB + F^(theta_d'), A = tau - mu_v + F^(mu_x'), 6 Hz zero-phase filter,
r_c = lp(tau - G^(theta)) - M^ theta''. r_c does not contain the friction model, so it is the same for every scale.
Whole evaluation window and the samples with |theta''| < 0.5 rad/s^2.
-> data_r1/analysis/results/E1_friction_scale.csv (one row per trial and scale). Needs the raw logs."""
import copy
import sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from analyze_all import NAME, OUT, ROOT, friction, load, lp, replay_aif_belief, replay_ndob, rms, windows

THR = 0.5                                    # acceleration boundary of the low-acceleration samples [rad/s^2]
SCALES = (1.0, 0.8, 1.2)
rows = []
for f in sorted(ROOT.glob("2026*/E1_*")):
    mm = NAME.match(f.name)
    if not mm:
        continue
    exp, ld, ctrl, var, traj, rep = mm.groups()
    if ctrl not in ("C3", "C4") or var:
        continue
    p, meta, d = load(f)
    dt = 1.0 / p["rig"]["control_hz"]
    m = p["model"]; M = m["m1"] * m["L"] ** 2 / 3
    t, tau = d["t"], d["tau_ctrl"]
    acc = np.gradient(lp(d["dtheta"]), t)
    rc = lp(tau - m["m1"] * m["g"] * m["c"] * np.sin(d["theta"])) - M * acc
    w = windows(p, t, traj)
    lo = w & (np.abs(acc) < THR)
    for s in SCALES:
        q = copy.deepcopy(p)
        q["friction"]["scale"] = s
        fq = q["friction"]
        eN = lp(replay_ndob(q, d, dt) + friction(d["dtheta_d"], fq)) - rc
        muv, mux1 = replay_aif_belief(q, d, dt)
        eA = lp(tau - muv + friction(mux1, fq)) - rc
        rows.append({"trial": f.name, "run": ctrl, "traj": traj, "load": ld, "rep": int(rep), "scale": s,
                     "whole_N": rms(eN[w]), "whole_A": rms(eA[w]), "low_N": rms(eN[lo]), "low_A": rms(eA[lo])})
    print(f"\r{f.name:40s}", end="", flush=True)
print()
df = pd.DataFrame(rows)
df.to_csv(OUT / "E1_friction_scale.csv", index=False)
pd.set_option("display.width", 250)
key = ["run", "traj", "load"]
base = df[df.scale == 1.0].set_index("trial")
for s in SCALES:
    x = df[df.scale == s]
    c = x.groupby(key)[["low_N", "low_A", "whole_N", "whole_A"]].mean() * 1e3
    c["lowA<N"] = x.assign(b=x.low_A < x.low_N).groupby(key).b.sum()
    c["wholeA<N"] = x.assign(b=x.whole_A < x.whole_N).groupby(key).b.sum()
    print(f"scale {s}: cell means [1e-3 N m] and number of trials (of 10) in which the read-out is more accurate")
    print(c.round(1).to_string())
    ratio = c.low_N / c.low_A
    print(f"  |acc| < {THR}: read-out more accurate in {int((x.low_A < x.low_N).sum())}/{len(x)} trials, "
          f"cell ratio NDOB/read-out {ratio.min():.2f}-{ratio.max():.2f}")
    if s != 1.0:
        y = x.set_index("trial")
        rel = pd.DataFrame({k: y[k] / base.loc[y.index, k] - 1 for k in ("low_N", "low_A", "whole_N", "whole_A")})
        rel[key] = y[key]
        g = rel.groupby(["traj"])[["low_N", "low_A", "whole_N", "whole_A"]]
        print("  relative change of the per-trial error against scale 1.0 (min, max over trials), by trajectory")
        for tr, v in g:
            name = tr[0] if isinstance(tr, tuple) else tr
            print(f"    {name}: " + ", ".join(f"{k} {v[k].min() * 100:+.1f}..{v[k].max() * 100:+.1f} %"
                                              for k in ("low_N", "low_A", "whole_N", "whole_A")))
