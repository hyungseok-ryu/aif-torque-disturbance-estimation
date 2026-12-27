#!/usr/bin/env python3
"""Tables of the Supplementary Information (analysis code, outside the code hash; added 2026-12-27).

  cd code/analysis && python3 supplementary_tables.py
  -> data_r1/analysis/results/S_tables.tex   (tables S1-S7, each between "%% S<n>" marks)

Reads only result CSV files: E1_friction_scale (friction_sensitivity_check.py), E1_sensor_refit and
E1_reference_settings (reference_checks.py), E3_estimation (e3_estimation_check.py), E1_tests (analyze_all.py),
E1_secondary_tests (secondary_tests.py), E_accuracy_condition (accuracy_condition_check.py)."""
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

from analyze_all import OUT

RUN = {"C3": "NDOB", "C4": "AIF"}
CTRL = {"C1": "Baseline", "C3": "NDOB", "C4": "AIF"}
TRAJ = {"sine": "Sinusoid", "step": "Step"}
LOAD = {"L0": "None", "L1": "Light", "L2": "Heavy"}
KEY = ["run", "traj", "load"]


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); a = np.empty_like(p); m = 0.0
    for i, k in enumerate(o):
        m = max(m, (len(p) - i) * p[k]); a[k] = min(m, 1.0)
    return a


def s3(x):
    """Three significant digits without exponent (values in 10^-3 N m)."""
    return f"{x:.0f}" if x >= 99.95 else f"{x:.1f}"


def pv(p):
    if p >= 0.001:
        return f"{p:.3f}" if p < 0.0995 else f"{p:.2f}"
    e = int(np.floor(np.log10(p))); m = p / 10 ** e
    if round(m, 1) >= 10:
        m, e = 1.0, e + 1
    return rf"${m:.1f}\times10^{{{e}}}$"


def rows_run(fn, d):
    out, last = [], None
    for k in [(r, t, l) for r in ("C3", "C4") for t in ("sine", "step") for l in ("L0", "L1", "L2")]:
        head = f"{RUN[k[0]]} & {TRAJ[k[1]]}" if k[2] == "L0" else " & "
        if last and last != k[0]:
            out.append(r"\midrule")
        last = k[0]
        out.append(f"{head} & {LOAD[k[2]]} & " + " & ".join(fn(d.loc[(d.run == k[0]) & (d.traj == k[1]) & (d.load == k[2])])) + r" \\")
    return out


def main():
    T = {}
    # S1 friction model scaled, against r_c
    d = pd.read_csv(OUT / "E1_friction_scale.csv")

    def f1(x):
        c = []
        for s in (0.8, 1.0, 1.2):
            y = x[x.scale == s]
            c += [s3(y.whole_N.mean() * 1e3), s3(y.whole_A.mean() * 1e3), f"{int((y.whole_A < y.whole_N).sum())}/{len(y)}"]
        return c
    T["S1"] = rows_run(f1, d)
    for s in (0.8, 1.0, 1.2):
        y = d[d.scale == s]; g = y.groupby(KEY)[["low_N", "low_A"]].mean(); q = g.low_N / g.low_A
        print(f"S1 scale {s}: low-acceleration {int((y.low_A < y.low_N).sum())}/{len(y)}, ratio {q.min():.2f}-{q.max():.2f}")
    # S2 sensor-side reference
    d = pd.read_csv(OUT / "E1_sensor_refit.csv")
    ks = [k for k, _ in d.groupby(KEY)]
    P = {z: dict(zip(ks, holm([ttest_rel(x[f"N_{z}"], x[f"A_{z}"]).pvalue for _, x in d.groupby(KEY)]))) for z in ("model", "refit")}

    def f2(x):
        k = tuple(x[KEY].iloc[0]); c = []
        for z in ("model", "refit"):
            n, a = x[f"N_{z}"], x[f"A_{z}"]
            c += [s3(n.mean() * 1e3), s3(a.mean() * 1e3), f"{int((a < n).sum())}/{len(x)}", pv(P[z][k])]
        return c
    T["S2"] = rows_run(f2, d)
    # S3 settings of the command-side residual
    d = pd.read_csv(OUT / "E1_reference_settings.csv")
    lab = {"fc6": r"6~Hz, $\hat M$ (manuscript)", "fc4": r"4~Hz, $\hat M$", "fc10": r"10~Hz, $\hat M$",
           "M0.047": r"6~Hz, $0.047$~kg$\cdot$m$^2$ in $r_{\mathrm c}$"}
    T["S3"] = []
    for s, l in lab.items():
        x = d[d.setting == s]; g = x.groupby(KEY)[["low_N", "low_A"]].mean(); q = g.low_N / g.low_A
        T["S3"].append(f"{l} & {int((x.whole_A < x.whole_N).sum())}/120 & {int((x.low_A < x.low_N).sum())}/120 & "
                       f"{q.min():.2f}--{q.max():.2f} & {int((x.in_A < x.in_N).sum())}/120 & {int((x.out_N < x.out_A).sum())}/120" + r" \\")
        bad = x[x.low_A >= x.low_N].groupby(KEY).size()
        if len(bad):
            print("S3", s, "low-acceleration trials in which the NDOB is more accurate:", bad.to_dict(),
                  g.loc[bad.index].mul(1e3).round(1).to_dict())
    # S4 runs with varied AIF parameters
    d = pd.read_csv(OUT / "E3_estimation.csv")
    T["S4"] = []
    for (ka, pv0), x in sorted(d.groupby(["kappa_a", "log_pi_v0"])):
        n = len(x); note = " (selected)" if (ka, pv0) == (0.2, 4.0) else " (first submission)" if (ka, pv0) == (0.4, 2.0) else ""
        T["S4"].append(rf"$\kappa_a={ka:g}$, $\pi_{{v,0}}=e^{{{pv0:g}}}${note} & {n} & {s3(x.whole_N.mean()*1e3)} & {s3(x.whole_A.mean()*1e3)} & "
                       f"{int((x.whole_A < x.whole_N).sum())}/{n} & {s3(x.low_N.mean()*1e3)} & {s3(x.low_A.mean()*1e3)} & "
                       f"{int((x.low_A < x.low_N).sum())}/{n} & {s3(x.inertial_rms.mean()*1e3)}" + r" \\")
    # S5 planned primary comparisons, S6 planned secondary comparisons
    MET = {"rmse": (r"Position RMSE [$10^{-3}$ rad]", 1e3, 2), "vel_rmse": ("Velocity RMSE [rad/s]", 1, 4),
           "hf_tau": (r"Torque $>$10 Hz [N$\cdot$m]", 1, 4), "e_ss": (r"Steady-state error [$10^{-3}$ rad]", 1e3, 2),
           "iae": (r"IAE [rad$\cdot$s]", 1, 4), "t_r": ("Rise time [s]", 1, 4), "overshoot": (r"Overshoot [\%]", 1, 2)}
    d = pd.read_csv(OUT / "E1_tests.csv")
    T["S5"] = []
    for traj, mets in (("sine", ("rmse", "vel_rmse", "hf_tau")), ("step", ("e_ss", "iae", "t_r", "overshoot", "hf_tau"))):
        for m in mets:
            name, u, n = MET[m]
            T["S5"].append(rf"\multicolumn{{7}}{{l}}{{\textit{{{TRAJ[traj]}: {name}}}}} \\*")
            for l in ("L0", "L1", "L2"):
                for i, pr in enumerate(("C3-C4", "C1-C3", "C1-C4")):
                    x = d[(d.traj == traj) & (d.metric == m) & (d.load == l) & (d.pair == pr)]
                    if x.empty:
                        continue
                    x = x.iloc[0]; a, b = pr.split("-")
                    f = lambda v: f"${v * u:.{n}f}$"
                    ns = "" if max(x.p_welch_holm, x.p_mwu_holm) < 0.05 else r"$^\dagger$"
                    T["S5"].append(f"{LOAD[l] if i == 0 else ''} & {CTRL[a]} $-$ {CTRL[b]}{ns} & {f(x.mean_a)} & {f(x.mean_b)} & "
                                   f"{f(x['diff'])} [{f(x.ci_lo)}, {f(x.ci_hi)}] & {pv(x.p_welch_holm)} & {pv(x.p_mwu_holm)}" + r" \\")
            T["S5"].append(r"\addlinespace")
    d = pd.read_csv(OUT / "E1_secondary_tests.csv"); d = d[d.family == "secondary metric"]
    T["S6"] = []
    for m, name, n in (("max_tau", r"Peak torque [N$\cdot$m]", 3), ("t_s", "Settling time [s]", 3)):
        for traj in ("sine", "step"):
            for i, l in enumerate(("L0", "L1", "L2")):
                x = d[(d.metric == m) & (d.traj == traj) & (d.load == l)]
                if x.empty:
                    continue
                x = x.iloc[0]; f = lambda v: f"${v:.{n}f}$"
                T["S6"].append(f"{name + ', ' + TRAJ[traj].lower() if i == 0 else ''} & {LOAD[l]} & {f(x.C3)} & {f(x.C4)} & "
                               f"{f(x.C3 - x.C4)} [{f(x.ci_lo)}, {f(x.ci_hi)}] & {pv(x.p_welch_holm)} & {pv(x.p_mwu_holm)}" + r" \\")
    # S7 mean and standard deviation of the estimation errors over the trials
    d = pd.read_csv(OUT / "E_accuracy_condition.csv")
    d = d[(d.exp == "E1") & (d.X_inv == 1.0) & d.run.isin(["C3", "C4"])].copy()
    for e in ("N", "A"):
        d[f"low_{e}"] = np.sqrt(d[f"lo_sq_{e}"] / d.lo_n)
    r = pd.read_csv(OUT / "E1_sensor_refit.csv").rename(columns={"N_model": "rs_N", "A_model": "rs_A"})
    d = d.merge(r[["trial", "rs_N", "rs_A"]], on="trial", validate="one_to_one")
    cols = [f"{q}_{e}" for q in ("whole", "low", "rs") for e in ("N", "A")]
    T["S7"] = rows_run(lambda x: [f"${s3(x[c].mean() * 1e3)}\\pm{x[c].std() * 1e3:.1f}$" for c in cols], d)
    sd = d.groupby(KEY)[cols].std()
    print("S7 conditions in which the SD of the read-out error is the smaller:",
          {q: f"{int((sd[f'{q}_A'] < sd[f'{q}_N']).sum())}/{len(sd)}" for q in ("whole", "low", "rs")})
    open(OUT / "S_tables.tex", "w").write("\n".join(f"%% {k}\n" + "\n".join(v) for k, v in T.items()) + "\n")
    print({k: len(v) for k, v in T.items()})


if __name__ == "__main__":
    main()
