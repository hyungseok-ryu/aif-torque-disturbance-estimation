#!/usr/bin/env python3
"""Is any AIF setting non-dominated by the (velocity-filtered) NDOB family on the standard metrics?
(analysis code, outside the code hash; added 2026-12-08, model only, exploratory)

  cd code/analysis && python3 pareto_check.py
  -> data_r1/analysis/results/lin_pareto_L1.csv

Metrics, all fixed before looking (the common spec of 06_parameter_selection.md plus the standard margins):
  sine RMSE per rad (0.1 rad / 8 s, friction off)        lower is better
  noise torque (sigma_v = 0.05 rad/s)                     lower
  step t95 (0.1 rad step, friction off)                   lower
  extra input delay that keeps stability [ticks]          higher
  upper actuator-gain margin k_hi                         higher
Admissible = stable, HF damping >= 0.2, overshoot <= 5 %. L1 plant, theta0 = 0.
An AIF setting is dominated if one admissible NDOB setting is at least as good on all five metrics.
For each AIF setting the script lists, per metric, whether any admissible NDOB setting that matches it on the
other four is worse on that one (= the metric on which the AIF setting is not dominated).
"""
import copy
import math

import numpy as np
import pandas as pd
import yaml

from filtered_pid_check import Filtered, evaluate, jacobians
from linear_analysis import AIF, OUT, ROOT, ctrl_jacobians, lm
from robustness_analysis import closed_loop_ext, stable

METRICS = [("rmse_per_rad", -1), ("noise_torque", -1), ("step_t95", -1), ("delay_ticks", 1), ("gain_k_hi", 1)]


def margins(p, pl, base, fc):
    if base == "C4":
        jac = ctrl_jacobians(p, "C4", 0.0)
    else:
        make = (lambda q: Filtered(lm.CTRL[base](q), fc)) if fc else (lambda q: lm.CTRL[base](q))
        jac = jacobians(make(p))
    n = 0
    while n < 150 and stable(closed_loop_ext(p, pl, "x", 0.0, n + 1, jac=jac)[0]):
        n += 1
    ks = np.exp(np.linspace(0.0, math.log(30), 200))
    khi = ks[-1]
    for k in ks:
        if not stable(closed_loop_ext(p, pl, "x", 0.0, 0, k, jac=jac)[0]):
            khi = k
            break
    return n, khi


def main():
    p0 = yaml.safe_load(open(AIF / "config" / "params.yaml"))
    pl = yaml.safe_load(open(ROOT / "analysis" / "plant_L1.yaml"))
    rows = []
    aif = [({"aif": {"kappa_a": k}}, f"AIF kappa_a {k}") for k in (0.1, 0.15, 0.2, 0.3, 0.4)] + \
          [({"aif": {"log_pi_v": [v, 0.0, 0.0]}}, f"AIF pi_v0 e^{v:g}") for v in (3.0, 4.5, 5.0)]
    for ov, lab in aif:
        p = copy.deepcopy(p0)
        for s, kv in ov.items():
            p[s].update(kv)
        r = evaluate(p, pl, "C4", None, lab)
        r["delay_ticks"], r["gain_k_hi"] = margins(p, pl, "C4", None)
        rows.append(r)
        print(r, flush=True)
    for fc in (None, 40.0, 20.0, 10.0, 7.0, 5.0, 3.0):
        for x in (0.25, 0.5, 0.75, 1.0, 1.5, 2.5):
            p = copy.deepcopy(p0)
            p["ndob"]["X_inv"] = x
            r = evaluate(p, pl, "C3", fc, f"NDOB X_inv {x} f_c {fc}")
            r["delay_ticks"], r["gain_k_hi"] = margins(p, pl, "C3", fc)
            rows.append(r)
            print(r, flush=True)
    df = pd.DataFrame(rows)
    df["admissible"] = df.stable & (df.weakest_hf_damping >= 0.2) & (df.step_overshoot_pct <= 5.0)
    nd = df[(df.ctrl == "C3") & df.admissible]
    better = lambda a, b, sgn: (b - a) * sgn >= -1e-12   # b at least as good as a
    out = []
    for _, a in df[df.ctrl == "C4"].iterrows():
        dom = [r.setting for _, r in nd.iterrows() if all(better(a[m], r[m], s) for m, s in METRICS)]
        # metrics on which a is not dominated: some NDOB matches it on the other four but is worse on this one
        edge = []
        for m, s in METRICS:
            others = [(mm, ss) for mm, ss in METRICS if mm != m]
            cand = nd[[all(better(a[mm], r[mm], ss) for mm, ss in others) for _, r in nd.iterrows()]]
            if len(cand) and not any(better(a[m], r[m], s) for _, r in cand.iterrows()):
                edge.append(m)
            if not len(cand):
                edge.append(f"{m}(no NDOB matches the other four)")
        out.append({"aif_setting": a.setting, "admissible": a.admissible, "dominated_by": "; ".join(dom[:4]),
                    "n_dominating": len(dom), "aif_unique_on": "; ".join(edge)})
    od = pd.DataFrame(out)
    pd.concat([df, od], ignore_index=True).to_csv(OUT / "lin_pareto_L1.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 120)
    cols = ["setting", "admissible", "rmse_per_rad", "noise_torque", "step_t95", "step_overshoot_pct",
            "weakest_hf_damping", "delay_ticks", "gain_k_hi"]
    print(df[cols].to_string(float_format=lambda v: f"{v:.4g}"))
    print(od.to_string())


if __name__ == "__main__":
    main()
