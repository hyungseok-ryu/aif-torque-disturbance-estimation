#!/usr/bin/env python3
"""Fit a two-mass + delay model to the identification FRF (tools/ident_frf.py output).

Model (output-referred units, linear around theta = 0):
  J_r th_r'' = tau(t - D) - k (th_r - th_L) - c (th_r' - th_L') - b_r th_r'
  I_L th_L'' = k (th_r - th_L) + c (th_r' - th_L') - k_g th_L - b_L th_L'
measured: rotor-side velocity th_r' (driver encoder). k_g = gravity stiffness
(fixed from the measured gravity coefficient). b_r, b_L: viscous equivalents of
friction at the excitation amplitude (describing-function sense).
Fit: least squares on log(H_model / H_meas) (log magnitude and phase) over the
lines with relative error < 0.1.

usage: python3 tools/fit_plant.py <frf.csv> <k_g> [--save params.yaml]
"""
import math
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

NAMES = ["J_r", "I_L", "k", "c", "b_r", "b_L", "D"]


def H_vel(p, w, kg):
    Jr, IL, k, c, br, bL, D = p
    s = 1j * w
    A = Jr * s**2 + (c + br) * s + k
    B = IL * s**2 + (c + bL) * s + k + kg
    C = c * s + k
    return s * B / (A * B - C * C) * np.exp(-s * D)


def main():
    t = pd.read_csv(sys.argv[1])
    kg = float(sys.argv[2])
    use = t.vel_relerr < 0.1
    w = 2 * np.pi * t.f[use].to_numpy()
    Hm = (t.vel_mag[use] * np.exp(1j * np.radians(t.vel_ph[use]))).to_numpy()

    def res(q):
        p = np.exp(q)
        r = np.log(H_vel(p, w, kg) / Hm)
        return np.concatenate([r.real, np.angle(np.exp(1j * r.imag))])

    best = None
    for Jr0 in (0.008, 0.015, 0.025):
        for k0 in (200, 400, 800):
            q0 = np.log([Jr0, 0.05, k0, 0.5, 0.3, 0.1, 0.0025])
            sol = least_squares(res, q0, method="lm", max_nfev=20000)
            if best is None or sol.cost < best.cost:
                best = sol
    p = np.exp(best.x)
    r = best.fun
    n = len(r) // 2
    print(f"lines used {n}; rms log-mag error {np.sqrt(np.mean(r[:n]**2)):.3f}, rms phase error "
          f"{math.degrees(np.sqrt(np.mean(r[n:]**2))):.1f} deg")
    for nm, v in zip(NAMES, p):
        print(f"  {nm:4s} = {v:.5g}")
    Jr, IL, k, c, br, bL, D = p
    print(f"  anti-resonance sqrt((k+k_g)/I_L) = {math.sqrt((k+kg)/IL)/2/math.pi:.1f} Hz, "
          f"resonance ~ sqrt(k (1/J_r + 1/I_L)) = {math.sqrt(k*(1/Jr+1/IL))/2/math.pi:.1f} Hz, "
          f"total inertia {Jr+IL:.4f}")
    print(f"{'f':>7} {'|H| meas':>9} {'model':>8} {'ph meas':>8} {'model':>8}")
    Hf = H_vel(p, 2 * np.pi * t.f.to_numpy(), kg)
    for i, row in t.iterrows():
        print(f"{row.f:7.1f} {row.vel_mag:9.4f} {abs(Hf[i]):8.4f} {row.vel_ph:8.1f} "
              f"{math.degrees(np.angle(Hf[i]) - 2*np.pi*round((np.angle(Hf[i]) - math.radians(row.vel_ph))/(2*np.pi))):8.1f}"
              f"{'' if row.vel_relerr < 0.1 else '  (not used)'}")
    if "--save" in sys.argv:
        import yaml
        path = sys.argv[sys.argv.index("--save") + 1]
        out = {nm: float(v) for nm, v in zip(NAMES, p)}
        out["k_g"] = kg
        out["source"] = sys.argv[1]
        yaml.safe_dump(out, open(path, "w"), sort_keys=False)
        print(f"saved {path}")


if __name__ == "__main__":
    main()
