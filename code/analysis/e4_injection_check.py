"""How much of the injected torque of E4 appears in the lumped disturbance and in the estimates
(analysis code, outside the code hash; added 2026-12-15, exploratory).

In E4 the link is held at 0.5 rad and a known torque d_inj is added in software to the controller output: a step of
1.0 N m (5-10 s) and a sinusoid of 0.5 N m at 0.5 Hz (15-25 s). In the convention of tau_d the injected disturbance is
-d_inj. The command-side residual r_c = lp(tau - G^(theta)) - M^ theta'' contains -d_inj and the friction of the
actuator; near rest the static friction balances a part of the injected torque, and this part appears neither in the
motion nor in the command. The script compares r_c and the estimates (NDOB N, AIF read-out A, static residual Q, each
with its own friction term and after the 6 Hz filter, as in estimation_conditions.py) with -d_inj:
  sinusoid: ratio of the complex amplitudes at 0.5 Hz over four whole periods (16-24 s) -> amplitude ratio and lag;
  step:     change of the mean from 4-5 s (before the step) to 9-10 s (end of the step), against the injected 1.0 N m.
The remainder r_c + d_inj is the part of the lumped disturbance that is not the injected torque (friction and model
error); its mean before and at the end of the step and its 0.5 Hz amplitude are also written.
-> data_r1/analysis/results/E4_injection.csv (one row per E4 trial of the NDOB and AIF runs). Needs the raw logs."""
import math
import sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from analyze_all import NAME, OUT, ROOT, load
from estimation_conditions import amp, estimates

F0 = 0.5                                     # frequency of the injected sinusoid [Hz]
rows = []
for f in sorted(ROOT.glob("2026*/E4_*")):
    mm = NAME.match(f.name)
    if not mm:
        continue
    exp, ld, ctrl, var, traj, rep = mm.groups()
    if ctrl not in ("C3", "C4") or var:
        continue
    p, meta, d = load(f)
    t, vel, acc, rc, err, filt = estimates(p, d)
    m = p["model"]; M = m["m1"] * m["L"] ** 2 / 3
    sig = {"rc": rc, "N": filt["N"], "A": filt["A"], "Q": rc + M * acc}
    dist = -d["d_inj"]                       # injected disturbance in the convention of tau_d
    rest = rc - dist                         # lumped disturbance without the injected torque
    r = {"trial": f.name, "run": ctrl}
    k = (t >= 16.0) & (t < 24.0)             # four whole periods
    ad = amp(dist[k], t[k], F0)
    r["dinj_amp"] = abs(ad)
    for tag, x in sig.items():
        ax = amp(x[k], t[k], F0)
        r[f"amp_ratio_{tag}"] = abs(ax) / abs(ad)
        r[f"lag_ms_{tag}"] = -float(np.angle(ax / ad)) / (2 * math.pi * F0) * 1e3
    r["rest_amp"] = abs(amp(rest[k], t[k], F0))
    r["sine_theta_pp"] = float(np.ptp(d["theta"][k]))
    r["sine_vel_rms"] = float(np.sqrt(np.mean(vel[k] ** 2)))
    b, s = (t >= 4.0) & (t < 5.0), (t >= 9.0) & (t < 10.0)
    r["dinj_step"] = float(np.mean(dist[s]) - np.mean(dist[b]))
    for tag, x in sig.items():
        r[f"step_change_{tag}"] = float(np.mean(x[s]) - np.mean(x[b]))
    r["rest_before"], r["rest_end"] = float(np.mean(rest[b])), float(np.mean(rest[s]))
    rows.append(r)
    print(f"\r{f.name:40s}", end="", flush=True)
print()
df = pd.DataFrame(rows)
df.to_csv(OUT / "E4_injection.csv", index=False)
pd.set_option("display.width", 250)
print("Sinusoid (0.5 Hz, 16-24 s): amplitude / injected amplitude, and lag behind -d_inj [ms]")
print(df[["trial", "dinj_amp"] + [f"amp_ratio_{e}" for e in ("rc", "N", "A", "Q")]
         + [f"lag_ms_{e}" for e in ("rc", "N", "A", "Q")]].round(3).to_string(index=False))
print("Step: change from 4-5 s to 9-10 s [N m] (injected: dinj_step)")
print(df[["trial", "dinj_step"] + [f"step_change_{e}" for e in ("rc", "N", "A", "Q")]].round(3).to_string(index=False))
print("Lumped disturbance without the injected torque, r_c + d_inj [N m]; position and velocity during the sinusoid")
print(df[["trial", "rest_before", "rest_end", "rest_amp", "sine_theta_pp", "sine_vel_rms"]].round(4).to_string(index=False))
g = df.groupby("run")
print("Ranges per run type (min, max)")
for c in ("amp_ratio_rc", "lag_ms_rc", "amp_ratio_N", "amp_ratio_A", "amp_ratio_Q", "step_change_rc", "step_change_N",
          "step_change_A", "step_change_Q"):
    print(f"  {c:16s}", {k: (round(float(v.min()), 3), round(float(v.max()), 3)) for k, v in g[c]})
