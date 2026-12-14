#!/usr/bin/env python3
"""Secondary E1 comparisons C3 vs C4 (analysis code, outside the code hash; added 2026-12-08).

  cd code/analysis && python3 secondary_tests.py      (needs trial_metrics.csv from analyze_all.py)
  -> data_r1/analysis/results/E1_secondary_tests.csv

Metrics computed by analyze_all.py (manuscript Table 2: peak torque, settling time) but not in the primary test
family of E1_tests.csv; tested here as a separate family (Holm within it), so the primary family is unchanged.
- max_tau (peak |motor command| in the evaluation window), sine and step; t_s (step).
- Load sensitivity: ratio of the cell means L2 / L0 (sine RMSE, step IAE, step e_ss) per controller and the
  ratio of these ratios C3 / C4, with a 95 % bootstrap CI (trials resampled within each cell, 10000 draws).
"""
import numpy as np
import pandas as pd
from scipy import stats

from analyze_all import OUT, boot_ci, hedges_g, holm


def main():
    df = pd.read_csv(OUT / "trial_metrics.csv")
    e1 = df[df.exp == "E1"]
    rng = np.random.default_rng(20261208)
    rows = []
    for (ld, tr), g in e1.groupby(["load", "traj"]):
        for m in (["max_tau", "t_s"] if tr == "step" else ["max_tau"]):
            a = g[g.ctrl == "C3"][m].dropna().to_numpy()
            b = g[g.ctrl == "C4"][m].dropna().to_numpy()
            lo, hi = boot_ci(a, b, rng)
            rows.append({"family": "secondary metric", "load": ld, "traj": tr, "metric": m, "C3": a.mean(),
                         "C4": b.mean(), "C4_vs_C3_pct": (b.mean() / a.mean() - 1) * 100, "ci_lo": lo, "ci_hi": hi,
                         "hedges_g": hedges_g(a, b), "p_welch": stats.ttest_ind(a, b, equal_var=False).pvalue,
                         "p_mwu": stats.mannwhitneyu(a, b, method="exact").pvalue})
    for tr, m in (("sine", "rmse"), ("step", "iae"), ("step", "e_ss")):
        x = {(c, ld): e1[(e1.traj == tr) & (e1.ctrl == c) & (e1.load == ld)][m].to_numpy()
             for c in ("C3", "C4") for ld in ("L0", "L2")}
        rr = lambda d, c: d[(c, "L2")].mean() / d[(c, "L0")].mean()
        est = rr(x, "C3") / rr(x, "C4")
        bs = []
        for _ in range(10000):
            d = {k: rng.choice(v, len(v)) for k, v in x.items()}
            bs.append(rr(d, "C3") / rr(d, "C4"))
        rows.append({"family": "load sensitivity", "traj": tr, "metric": f"{m} L2/L0",
                     "C3": rr(x, "C3"), "C4": rr(x, "C4"), "ratio_C3_over_C4": est,
                     "ci_lo": float(np.percentile(bs, 2.5)), "ci_hi": float(np.percentile(bs, 97.5))})
    out = pd.DataFrame(rows)
    k = out.family == "secondary metric"
    out.loc[k, "p_welch_holm"] = holm(out.loc[k, "p_welch"].to_numpy())
    out.loc[k, "p_mwu_holm"] = holm(out.loc[k, "p_mwu"].to_numpy())
    out.to_csv(OUT / "E1_secondary_tests.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(out.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
