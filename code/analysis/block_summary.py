#!/usr/bin/env python3
"""Quick summary of an E1 / E4 block (mean +- std over repetitions), for checking
a block right after it ran. Not the paper analysis (that uses the 6 Hz
zero-phase filter and the plan section 7 metrics).

  python3 code/analysis/block_summary.py <data root> E1 L0
  python3 code/analysis/block_summary.py <data root> E4 L0
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.signal import butter, filtfilt

BH, AH = butter(4, 10 / 250, "high")


def one(f):
    m = yaml.safe_load(open(f / "meta.yaml")); p = yaml.safe_load(open(f / "params.yaml"))
    d = pd.read_csv(f / "data.csv", comment="#")
    t, th, td = d.t.values, d.theta.values, d.theta_d.values
    o = {"ok": m["result"]["completed"], "tau": float(m["result"]["max_abs_tau_raw"]),
         "hf": float(np.std(filtfilt(BH, AH, d.tau_motor.values))), "zero": float(m["sensor_zero"])}
    tr = m["trajectory"]
    if tr.startswith("step"):
        s = p["reference"]["step"]; t0, A = s["hold_before"], s["amplitude"]
        k = (t >= t0) & (t < t0 + s["hold_high"]); y = th[k] / A
        o["over"] = max(0, y.max() - 1) * 100; o["t95"] = t[k][np.argmax(y >= 0.95)] - t0 if (y >= 0.95).any() else float("nan")
        o["ess"] = np.mean(np.abs(td - th)[(t >= t0 + s["hold_high"] - 0.5) & (t < t0 + s["hold_high"])])
    elif tr.startswith("sine"):
        s = p["reference"]["sine"]
        w = (t >= (s["eval_cycles"][0] - 1) * s["period"]) & (t < s["eval_cycles"][1] * s["period"])
        o["rmse"] = np.sqrt(np.mean((td[w] - th[w]) ** 2)); o["maxe"] = np.max(np.abs(td[w] - th[w]))
    else:  # hold + E4 injection
        e = td - th
        o["e_step"] = np.max(np.abs(e[(t >= 5) & (t < 10)])); o["e_step_end"] = np.mean(np.abs(e[(t >= 9) & (t < 10)]))
        o["e_sine"] = np.sqrt(np.mean(e[(t >= 15) & (t < 25)] ** 2))
    return tr.split()[0], o


def main():
    root, exp, load = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    groups = {}
    for f in sorted(glob.glob(str(root / "2*" / f"{exp}_{load}_*_r*"))):
        if "_retry" in f:
            continue
        ctrl = Path(f).name.split("_")[2]
        tr, o = one(Path(f))
        groups.setdefault((tr, ctrl), []).append(o)
    keys = {"step": ["over", "t95", "ess"], "sine": ["rmse", "maxe"], "hold": ["e_step", "e_step_end", "e_sine"]}
    for (tr, ctrl), rows in sorted(groups.items()):
        ks = keys.get(tr, keys["hold"]) + ["hf", "tau"]
        txt = "  ".join(f"{k} {np.mean([r[k] for r in rows]):.4g}+-{np.std([r[k] for r in rows]):.2g}" for k in ks)
        print(f"{exp} {load} {tr:5s} {ctrl}: n={len(rows)} completed {sum(r['ok'] for r in rows)}  {txt}")
    z = [r["zero"] for rows in groups.values() for r in rows]
    print(f"sensor zero over the block: {min(z):+.3f} .. {max(z):+.3f} N*m")


if __name__ == "__main__":
    main()
