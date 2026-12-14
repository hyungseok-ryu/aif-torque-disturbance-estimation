#!/usr/bin/env python3
"""E0-c / V5: torque-sensor zero drift from a ZERO trial (run_trial --ctrl ZERO).

The link hangs at theta = 0 with zero torque, so the sensor should read its
zero. Drift = change of the sensor (minus the trial's own zero) over the
record: linear trend, per-minute means and the largest deviation.
Plan target: < 0.05 N*m per 10 min.

usage: python3 tools/sensor_drift.py <trial folder>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def main():
    folder = Path(sys.argv[1])
    meta = yaml.safe_load((folder / "meta.yaml").read_text())
    d = pd.read_csv(folder / "data.csv", comment="#")
    z = float(meta["sensor_zero"])
    t = d["t"].to_numpy()
    s = d["sensor_raw"].to_numpy() - z
    th = d["theta"].to_numpy()
    span = t[-1] - t[0]
    slope, icpt = np.polyfit(t, s, 1)
    print(f"{folder.name}: {span/60:.1f} min, theta {th.min():+.4f} .. {th.max():+.4f} rad")
    print(f"  sensor - zero: mean {s.mean():+.4f}, std {s.std():.4f} N*m")
    print(f"  linear trend {slope*600:+.4f} N*m per 10 min (plan: |drift| < 0.05)")
    mins = np.floor((t - t[0]) / 60).astype(int)
    means = [s[mins == m].mean() for m in range(mins.max() + 1)]
    print("  per-minute mean: " + " ".join(f"{m:+.3f}" for m in means))
    dev = max(abs(m - means[0]) for m in means)
    print(f"  largest change of a minute mean from the first minute: {dev:.4f} N*m")
    ok = abs(slope * 600) < 0.05 and dev < 0.05
    print("PASSED" if ok else "FAILED")


if __name__ == "__main__":
    main()
