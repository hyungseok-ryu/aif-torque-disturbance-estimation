#!/usr/bin/env python3
"""Table 2 of the revised manuscript: disturbance-estimation summary of E1 (analysis code, outside the code hash;
2026-12-08).

  cd code/analysis && python3 paper_table2.py
  -> data_r1/analysis/results/T2_estimation.csv, T2_tests.csv
  -> data_r1/analysis/results/T2_table.tex  (authors' table style: \\hline, bold headers, footnote definitions)
     The table lives inside material/revision/main.tex (author request, 2026-12-08: one manuscript file, no
     \\input). After a rerun, paste T2_table.tex over the table environment of Table 2 in main.tex.

Content (estimation only; the control numbers are written on Fig. 5):
  rows     NDOB runs (C3) and AIF runs (C4) x sinusoid / step x payload L0 / L1 / L2, n = 10 trials each.
           Both run types are shown because the estimate noise depends on the closed loop (the AIF read-out uses the
           applied torque, so in NDOB runs it inherits the NDOB loop's torque vibration).
  R3       friction-neutral command-side residual; same-run replay of both estimators (whole trial, and the samples
           with |theta''| < 0.5 rad/s^2 of the evaluation window pooled per trial).
  static   the static residual of the command, Q = tau - G^(theta) - F^(theta'), from static_residual_check.py
           (no inference; added 2026-12-15 as a third estimate in the two r_c blocks, exploratory).
           Until 2026-12-15 the low-acceleration values were pooled from the two lowest bins of
           estimation_conditions.py, which sets the RMSE of a bin with fewer than 50 samples to NaN: the squared error
           of such a bin was dropped while its samples stayed in the count (5 step trials, values up to 7 % too low).
           They are now taken from the per-trial sums of static_residual_check.py for all three estimates; the
           sinusoidal values, the counts and the range of the NDOB/AIF ratio (1.3-3.8) did not change.
  noise    RMS above 10 Hz of the unfiltered estimate with its own friction term, the signal whose error is
           reported (hf_N, hf_A of analyze_estimation.py).
  R1       link-side torque-sensor reference, and the actuator-side term (RMS of R2 - R1: friction-model error and
           rotor inertia) that R1 cannot see.
  tests    paired t-test of the per-trial RMSE difference (AIF - NDOB) for every R3 cell (24 tests), Holm-corrected.

The table text uses the manuscript symbols: r_c = R3 (command-side residual), r_s = R1 (torque-sensor reference),
and \\eqref labels of material/revision/main.tex, so the table compiles only inside the manuscript.
Evidence level written in the footnote: the planned reference is r_s; r_c was introduced during the analysis; the
low-acceleration and noise columns are exploratory (04 section 7, 07 section 14.1).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from analyze_all import OUT

TEX = OUT / "T2_table.tex"
THR = 0.5
LOADS = ("L0", "L1", "L2")
LOADNAME = {"L0": "None", "L1": "Light", "L2": "Heavy"}
RUNNAME = {"C3": "NDOB runs", "C4": "AIF runs"}
RUNLABEL = {"C3": "Runs of the NDOB-based controller", "C4": "Runs of the AIF-based controller"}
TRAJNAME = {"sine": "Sinusoid", "step": "Step"}


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def trials():
    ee = pd.read_csv(OUT / "E_estimators.csv")
    tm = pd.read_csv(OUT / "trial_metrics.csv", keep_default_na=False, na_values=[""])
    ca = pd.read_csv(OUT / "E_conditions_acc.csv")
    sr = pd.read_csv(OUT / "E_static_residual.csv")
    m = ee[(ee.exp == "E1") & ee.run.isin(["C3", "C4"])].merge(
        tm[["trial", "est_rmse_N", "est_rmse_A", "act_side_rms"]], on="trial")
    c = ca[ca.exp == "E1"].copy()
    tot = c.groupby("trial").n.sum()
    n_lo = c[c.hi <= THR].groupby("trial").n.sum()
    q = sr[sr.exp == "E1"].set_index("trial")
    assert (q.low_n == n_lo.loc[q.index]).all()
    g = pd.DataFrame({"share": q.low_n / tot.loc[q.index], "whole_Q": q.whole_Q,
                      **{f"low_{e}": np.sqrt(q[f"low_sq_{e}"] / q.low_n) for e in ("N", "A", "Q")}})
    m = m.merge(g, left_on="trial", right_index=True)
    w = q.loc[m.trial]
    assert np.allclose(m.rmse_N, w.whole_N, rtol=1e-9) and np.allclose(m.rmse_A, w.whole_A, rtol=1e-9)
    return m


def main():
    m = trials()
    rows, tests = [], []
    for run in ("C3", "C4"):
        for traj in ("sine", "step"):
            for ld in LOADS:
                q = m[(m.run == run) & (m.traj == traj) & (m.load == ld)]
                r = {"run": run, "traj": traj, "load": ld, "n": len(q)}
                for key, a, b, c in (("whole", "rmse_N", "rmse_A", "whole_Q"), ("low", "low_N", "low_A", "low_Q")):
                    r[f"{key}_N"], r[f"{key}_A"], r[f"{key}_Q"] = q[a].mean(), q[b].mean(), q[c].mean()
                    r[f"{key}_Abetter"] = int((q[b] < q[a]).sum())
                    r[f"{key}_Q_lt_N"] = int((q[c] < q[a]).sum())
                    r[f"{key}_Q_lt_A"] = int((q[c] < q[b]).sum())
                    r[f"{key}_ratio_N_over_A"] = q[a].mean() / q[b].mean()
                    r[f"{key}_ratio_Q_over_A"] = q[c].mean() / q[b].mean()
                    tests.append({"run": run, "traj": traj, "load": ld, "subset": key,
                                  "p_t": stats.ttest_rel(q[b], q[a]).pvalue})
                r["low_share"] = q.share.mean()
                r["noise_N"], r["noise_A"] = q.hf_N.mean(), q.hf_A.mean()
                r["R1_N"], r["R1_A"], r["act_side"] = q.est_rmse_N.mean(), q.est_rmse_A.mean(), q.act_side_rms.mean()
                rows.append(r)
    t = pd.DataFrame(rows)
    ts = pd.DataFrame(tests)
    ts["p_holm"] = holm(ts.p_t)
    t.to_csv(OUT / "T2_estimation.csv", index=False)
    ts.to_csv(OUT / "T2_tests.csv", index=False)

    pd.set_option("display.width", 250)
    print(t.round(4).to_string(index=False))
    print(ts.to_string(index=False))
    ns = ts[ts.p_holm >= 0.01]
    print("not p_holm < 0.01:", ns.to_dict("records"))
    print("max p_holm:", ts.p_holm.max())
    low = t.low_N / t.low_A
    print(f"low-acceleration N/A ratio {low.min():.2f}-{low.max():.2f}; AIF better in "
          f"{t.low_Abetter.sum()}/{t.n.sum()} trials; share sine {t[t.traj == 'sine'].low_share.min():.2f}-"
          f"{t[t.traj == 'sine'].low_share.max():.2f}, step {t[t.traj == 'step'].low_share.min():.2f}-"
          f"{t[t.traj == 'step'].low_share.max():.2f}")
    sine, step = t[t.traj == "sine"], t[t.traj == "step"]
    print(f"static residual: low acceleration below NDOB in {t.low_Q_lt_N.sum()}/{t.n.sum()} trials, below AIF in "
          f"{t.low_Q_lt_A.sum()}/{t.n.sum()}; whole trial Q/A sinusoid {sine.whole_ratio_Q_over_A.min():.2f}-"
          f"{sine.whole_ratio_Q_over_A.max():.2f}, step {step.whole_ratio_Q_over_A.min():.2f}-"
          f"{step.whole_ratio_Q_over_A.max():.2f} (AIF below Q in {(step.n - step.whole_Q_lt_A).sum()}/{step.n.sum()} "
          f"step trials)")
    write_tex(t, ts)


def f3(v):
    """Value in 1e-3 N m: three significant figures at most, one decimal below 100."""
    v *= 1e3
    return f"{v:.0f}" if v >= 100 else f"{v:.1f}"


def cells(*v):
    """Cells of one group (NDOB, AIF and, in the r_c blocks, the static residual); the lowest (best) one in bold,
    as in the first-submission tables."""
    lo = min(v)
    return " & ".join(f"\\textbf{{{f3(x)}}}" if x == lo and list(v).count(lo) == 1 else f3(x) for x in v)


def write_tex(t, ts):
    ns = ts[ts.p_holm >= 0.01]
    if len(ns):
        exc = "; ".join(f"{RUNNAME[r.run]}, {TRAJNAME[r.traj].lower()}, {LOADNAME[r.load].lower()} payload, "
                        f"{'whole trial' if r.subset == 'whole' else 'low acceleration'} ($p_\\mathrm{{Holm}}$ = "
                        f"{r.p_holm:.2f})" for r in ns.itertuples())
        stat = (f"all $p_\\mathrm{{Holm}} < 0.01$ except {exc}.")
    else:
        stat = "all $p_\\mathrm{Holm} < 0.01$."
    L = []
    L.append("\\begin{table}[!ht]")
    L.append("\\caption{\\textbf{Disturbance estimation of the NDOB, the AIF read-out and the static residual on "
             "the same runs (E1, $n=10$ trials per row).} Values in $10^{-3}$~N$\\cdot$m.}")
    L.append("\\label{tab:estimation}")
    L.append("\\centering")
    L.append("\\resizebox{\\textwidth}{!}{%")
    L.append("\\begin{tabular}{ll|cccc|cccc|cc|ccc}")
    L.append("\\hline")
    L.append(" & & \\multicolumn{4}{c|}{\\textbf{Whole trial ($r_{\\mathrm{c}}$)$^\\ast$}} "
             "& \\multicolumn{4}{c|}{\\textbf{$|\\ddot{\\theta}|<0.5$~rad/s$^2$ ($r_{\\mathrm{c}}$)$^\\ast$}} "
             "& \\multicolumn{2}{c|}{\\textbf{Noise $>$10~Hz$^\\ast$}} "
             "& \\multicolumn{3}{c}{\\textbf{Torque sensor ($r_{\\mathrm{s}}$)}} \\\\")
    L.append("\\cline{3-15}")
    L.append("\\textbf{Trajectory} & \\textbf{Payload} & \\textbf{NDOB} & \\textbf{AIF} & \\textbf{Static$^\\ast$} "
             "& \\textbf{AIF better} & \\textbf{NDOB} & \\textbf{AIF} & \\textbf{Static} & \\textbf{AIF better} "
             "& \\textbf{NDOB} & \\textbf{AIF} "
             "& \\textbf{NDOB} & \\textbf{AIF} & \\textbf{Actuator side} \\\\")
    L.append("\\hline")
    for run in ("C3", "C4"):
        L.append(f"\\multicolumn{{15}}{{l}}{{\\textit{{{RUNLABEL[run]}}}}} \\\\")
        for traj in ("sine", "step"):
            for i, ld in enumerate(LOADS):
                r = t[(t.run == run) & (t.traj == traj) & (t.load == ld)].iloc[0]
                L.append(f"{TRAJNAME[traj] if i == 0 else ''} & {LOADNAME[ld]} & "
                         f"{cells(r.whole_N, r.whole_A, r.whole_Q)} & {r.whole_Abetter}/{r.n} & "
                         f"{cells(r.low_N, r.low_A, r.low_Q)} & {r.low_Abetter}/{r.n} & "
                         f"{cells(r.noise_N, r.noise_A)} & "
                         f"{f3(r.R1_N)} & {f3(r.R1_A)} & {f3(r.act_side)} \\\\")
        L.append("\\hline")
    L.append("\\end{tabular}%")
    L.append("}")
    L.append("")
    L.append("\\vspace{1mm}")
    L.append("\\begin{minipage}{\\textwidth}\\footnotesize")
    # Footnote as trimmed for the manuscript (2026-12-09): definitions that the caption, the column heads or the
    # text already give (same-trial replay, share of low-acceleration samples) are not repeated here.
    L.append("\\textbf{Definitions.} "
             "$r_{\\mathrm{s}}$ is the link-side torque-sensor reference~\\eqref{eq:disturbance_reference} of the "
             "analysis plan, and $r_{\\mathrm{c}}$ the friction-neutral command-side "
             "residual~\\eqref{eq:command_residual}, introduced during the analysis. "
             "Entries are the mean over the trials of the RMSE after the 6~Hz evaluation filter (standard deviations in "
             "Supplementary Table~S7); "
             "\\emph{Static} is the static residual $\\tau-\\hat G(\\theta)-\\hat F(\\dot\\theta)$ of the command, "
             "which uses no inference; \\emph{AIF better} counts the trials in which the AIF error is lower than the "
             "NDOB error. "
             "$^\\ast$Exploratory. "
             "Noise is the RMS above 10~Hz of the unfiltered estimate. "
             "\\emph{Actuator side} is the RMS of the actuator-side terms that $r_{\\mathrm{s}}$ does not contain. "
             "Bold marks the lowest value of each group in the $r_{\\mathrm{c}}$ and noise columns. "
             "Paired $t$-tests on the per-trial RMSE difference between the NDOB and the AIF read-out, Holm-corrected "
             "over the 24 $r_{\\mathrm{c}}$ comparisons: " + stat)
    L.append("\\end{minipage}")
    L.append("\\end{table}")
    TEX.write_text("\n".join(L) + "\n")
    print("wrote", TEX)


if __name__ == "__main__":
    main()
