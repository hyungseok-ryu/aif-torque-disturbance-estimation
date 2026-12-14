#!/usr/bin/env python3
"""Frequency responses of an identification trial (run_trial --ctrl ID).

The input is the periodic multisine actually encoded (tau_sent). The first
period is discarded; the remaining whole periods are averaged synchronously.
For every excited line it computes
  H_eff  = effort / tau_sent       (command -> applied torque: actuator delay)
  H_vel  = dtheta / tau_sent       (command -> rotor-side velocity: plant + delay)
  H_sens = sensor  / tau_sent      (command -> link-side torque)
Responses are sampled before the row time by their age (motor_age_us,
sensor_age_us); the phases are corrected by +w*age so that they describe the
physical delay between applying the command and the response.
A noise estimate per line comes from the spread over the periods.

usage: python3 tools/ident_frf.py <trial folder> [--out FILE.csv]
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def frf(folder):
    folder = Path(folder)
    meta = yaml.safe_load((folder / "meta.yaml").read_text())
    params = yaml.safe_load((folder / "params.yaml").read_text())
    d = pd.read_csv(folder / "data.csv", comment="#")
    dt = 1.0 / params["rig"]["control_hz"]
    P = params["ident"]["period"]
    n = int(round(P / dt))
    freqs = np.array([float(f) for f in meta["ident"]["freqs"]])
    bins = np.round(freqs * P).astype(int)
    m = (len(d) - n) // n  # whole periods after the first
    if m < 2:
        raise SystemExit("need at least 3 periods")
    seg = slice(n, n + m * n)

    def spectra(x):
        x = np.asarray(x, float)[seg].reshape(m, n)
        return np.fft.rfft(x - x.mean(), axis=1)[:, bins]  # m x lines

    U = spectra(d["tau_sent"])
    age_m = d["motor_age_us"].mean() * 1e-6
    age_s = d["sensor_age_us"].mean() * 1e-6
    w = 2 * np.pi * freqs
    out = {"f": freqs}
    for name, col, age in [("eff", "effort", age_m), ("vel", "dtheta", age_m),
                           ("sens", "sensor_raw", age_s)]:
        Y = spectra(d[col])
        Hp = Y / U                          # per period
        H = Y.mean(0) / U.mean(0)           # averaged
        H = H * np.exp(1j * w * age)        # sample-age correction
        rel = np.std(Hp, axis=0) / np.sqrt(m) / np.abs(Y.mean(0) / U.mean(0))
        out[f"{name}_mag"] = np.abs(H)
        out[f"{name}_ph"] = np.degrees(np.unwrap(np.angle(H)))
        out[f"{name}_relerr"] = rel
    return meta, params, pd.DataFrame(out), age_m, age_s, m


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    folder = sys.argv[1]
    meta, params, t, age_m, age_s, m = frf(folder)
    print(f"{folder}: load {meta['load']}, {m} periods averaged, rms {float(meta['ident']['rms']):.2f} N m, "
          f"motor age {age_m*1e3:.2f} ms, sensor age {age_s*1e3:.2f} ms")
    # actuator delay from command -> effort: linear phase fit where the gain is near 1
    ok = (t.eff_relerr < 0.1) & (t.eff_mag > 0.5) & (t.eff_mag < 1.5)
    if ok.sum() >= 3:
        w = 2 * np.pi * t.f[ok]
        slope, icpt = np.polyfit(w, np.radians(t.eff_ph[ok]), 1)
        print(f"command -> applied torque: delay {-slope*1e3:.2f} ms (phase fit over {ok.sum()} lines, "
              f"intercept {math.degrees(icpt):+.1f} deg), gain {t.eff_mag[ok].mean():.3f}")
    print(f"{'f':>7} | {'|eff|':>6} {'ph':>7} | {'|vel|':>7} {'ph':>7} {'err':>5} | {'|sens|':>6} {'ph':>7} {'err':>5}")
    for _, r in t.iterrows():
        print(f"{r.f:7.1f} | {r.eff_mag:6.3f} {r.eff_ph:7.1f} | {r.vel_mag:7.4f} {r.vel_ph:7.1f} "
              f"{r.vel_relerr:5.2f} | {r.sens_mag:6.3f} {r.sens_ph:7.1f} {r.sens_relerr:5.2f}")
    if "--out" in sys.argv:
        path = sys.argv[sys.argv.index("--out") + 1]
        t.to_csv(path, index=False)
        print(f"saved {path}")


if __name__ == "__main__":
    main()
