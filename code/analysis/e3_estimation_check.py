"""Sensitivity of the estimator comparison to the AIF parameters
(analysis code, outside the code hash; added 2026-12-16, exploratory; for the replies to R3-6 and R4-7).

E3 varied the AIF parameters in sinusoidal tracking with the light payload (kappa_a = 0.1 and 0.4; pi_v0 = e^3 and e^5;
the combination T1: kappa_a = 0.4 with pi_v0 = e^2), three trials per setting. Here the NDOB (selected X^-1 = 1.0) and
the AIF beliefs (with the parameters of each run) are replayed on these runs and compared with the command-side
residual r_c exactly as in Table 2 (estimation_conditions.py, friction_sensitivity_check.py):
N = NDOB + F^(theta_d'), A = tau - mu_v + F^(mu_x'), 6 Hz zero-phase filter, r_c = lp(tau - G^(theta)) - M^ theta''.
Whole evaluation window and the samples with |theta''| < 0.5 rad/s^2. The ten E1 trials of the AIF-based controller
with the light payload (selected parameters) are included as the reference setting.
-> data_r1/analysis/results/E3_estimation.csv (one row per trial). Needs the raw logs."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from analyze_all import NAME, OUT, ROOT, friction, load, lp, replay_aif_belief, replay_ndob, rms, windows

THR = 0.5                                    # acceleration boundary of the low-acceleration samples [rad/s^2]
rows = []
folders = sorted(ROOT.glob("2026*/E3_*")) + sorted(ROOT.glob("2026*/E1_L1_C4_sine_*"))
for f in folders:
    mm = NAME.match(f.name)
    if not mm:
        continue
    exp, ld, ctrl, var, traj, rep = mm.groups()
    if ctrl != "C4" or traj != "sine":
        continue
    p, meta, d = load(f)
    dt = 1.0 / p["rig"]["control_hz"]
    m = p["model"]; M = m["m1"] * m["L"] ** 2 / 3
    t, tau = d["t"], d["tau_ctrl"]
    acc = np.gradient(lp(d["dtheta"]), t)
    rc = lp(tau - m["m1"] * m["g"] * m["c"] * np.sin(d["theta"])) - M * acc
    w = windows(p, t, traj)
    lo = w & (np.abs(acc) < THR)
    fq = p["friction"]
    eN = lp(replay_ndob(p, d, dt) + friction(d["dtheta_d"], fq)) - rc
    muv, mux1 = replay_aif_belief(p, d, dt)
    eA = lp(tau - muv + friction(mux1, fq)) - rc
    a = p["aif"]
    rows.append({"trial": f.name, "exp": exp, "setting": var or "selected", "rep": int(rep),
                 "kappa_a": a["kappa_a"], "log_pi_v0": a["log_pi_v"][0], "X_inv": p["ndob"]["X_inv"],
                 "whole_N": rms(eN[w]), "whole_A": rms(eA[w]), "low_N": rms(eN[lo]), "low_A": rms(eA[lo]),
                 "low_fraction": float(lo.sum() / w.sum()), "inertial_rms": rms(M * acc[w]),
                 "replay_check_muv": float(np.max(np.abs(muv[w] - d["mu_v0"][w])))})
df = pd.DataFrame(rows)
df.to_csv(OUT / "E3_estimation.csv", index=False)
pd.set_option("display.width", 250)
g = df.groupby(["exp", "setting", "kappa_a", "log_pi_v0"])
c = g[["whole_N", "whole_A", "low_N", "low_A", "inertial_rms"]].mean() * 1e3
c["n"] = g.size()
c["lowA<N"] = df.assign(b=df.low_A < df.low_N).groupby(["exp", "setting", "kappa_a", "log_pi_v0"]).b.sum()
c["wholeA<N"] = df.assign(b=df.whole_A < df.whole_N).groupby(["exp", "setting", "kappa_a", "log_pi_v0"]).b.sum()
c["low N/A"] = c.low_N / c.low_A
c["whole N/A"] = c.whole_N / c.whole_A
c["low_frac"] = g.low_fraction.mean()
print("cell means [1e-3 N m]; number of trials in which the read-out is more accurate")
print(c.round(2).to_string())
e3 = df[df.exp == "E3"]
r = e3.low_N / e3.low_A
print(f"E3: |acc| < {THR}: read-out more accurate in {int((e3.low_A < e3.low_N).sum())}/{len(e3)} trials, "
      f"per-trial ratio NDOB/read-out {r.min():.2f}-{r.max():.2f}")
print(f"E3: whole trial: read-out more accurate in {int((e3.whole_A < e3.whole_N).sum())}/{len(e3)} trials")
print(f"E3: whole-trial read-out error / RMS of the nominal inertial torque: "
      f"{(e3.whole_A / e3.inertial_rms).min():.3f}-{(e3.whole_A / e3.inertial_rms).max():.3f}")
print(f"replay check, max |mu_v replayed - logged| over all trials: {df.replay_check_muv.max():.2e} N m")
