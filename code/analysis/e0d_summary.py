#!/usr/bin/env python3
"""E0-d (06_parameter_selection.md section 9): does the rig show the same order
as the closed-loop model for the neighbours of the selected X_inv (C3) and
kappa_a (C4)?

  python3 code/analysis/e0d_summary.py <data root> [--sub precheck]

Per variant (mean +- std over repetitions):
  step: overshoot [%], t95 [s] (first time theta >= 0.95 of the step), e_ss
        [rad] (mean |error| over the last 0.5 s at the top)
  sine: RMSE [rad] over the evaluation cycles (params reference.sine.eval_cycles)
  both: rms of the command torque above 10 Hz (4th-order Butterworth high-pass,
        zero phase) = high-frequency vibration, the quantity the model's
        damping / noise spec is about
Model (tools/linmodel.py, identified L0 plant): weakest damping above 5 Hz,
velocity-noise torque, 1 rad step overshoot and t95 (linear plant).
Analysis code: not part of the code hash (it does not produce data).
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.signal import butter, filtfilt

AIF = (Path(__file__).resolve().parents[2] / "code/aif_exp")
sys.path.insert(0, str(AIF / "tools"))
import linmodel as lm  # noqa: E402

BH, AH = butter(4, 10 / 250, "high")


def metrics(folder):
    m = yaml.safe_load(open(folder / "meta.yaml"))
    p = yaml.safe_load(open(folder / "params.yaml"))
    d = pd.read_csv(folder / "data.csv", comment="#")
    t, th, td = d.t.values, d.theta.values, d.theta_d.values
    out = {"completed": bool(m["result"]["completed"]),
           "hf": float(np.std(filtfilt(BH, AH, d.tau_motor.values)))}
    if m["trajectory"].startswith("step"):
        s = p["reference"]["step"]
        t0, A = s["hold_before"], s["amplitude"]
        k = (t >= t0) & (t < t0 + s["hold_high"])
        y = th[k] / A
        out["over"] = max(0.0, y.max() - 1) * 100
        out["t95"] = float(t[k][np.argmax(y >= 0.95)] - t0) if (y >= 0.95).any() else float("nan")
        out["ess"] = float(np.mean(np.abs(td - th)[(t >= t0 + s["hold_high"] - 0.5) & (t < t0 + s["hold_high"])]))
    else:
        s = p["reference"]["sine"]
        w = (t >= (s["eval_cycles"][0] - 1) * s["period"]) & (t < s["eval_cycles"][1] * s["period"])
        out["rmse"] = float(np.sqrt(np.mean((td[w] - th[w]) ** 2)))
    return m, out


def model(ctrl, sets, pl):
    p = lm.load_params(str(AIF / "config/params.yaml"), sets)
    r = lm.report(p, pl, ctrl, 1.56e-3)
    th, _, _ = lm.simulate(p, pl, ctrl, lambda k: (1.0 if k >= 50 else 0.0, 0.0, 0.0), 1500, 1.56e-3)
    over, t95 = lm.step_metrics(th, 1.0, 50)
    return r["weakest_hf"][2], r["tau_noise"], over, t95


def main():
    root = Path(sys.argv[1])
    sub = sys.argv[sys.argv.index("--sub") + 1] if "--sub" in sys.argv else ""
    exp = yaml.safe_load(open(AIF / "config/experiments/E0d.yaml"))
    pl = yaml.safe_load(open(Path(__file__).resolve().parents[2] / "data_r1/analysis/plant_L0.yaml"))
    print(f"{'variant':10s} {'n':>2s} | {'step over %':>12s} {'t95 s':>13s} {'e_ss rad':>15s} | "
          f"{'sine RMSE':>15s} | {'HF>10Hz sine':>13s} {'step':>13s} || model: zeta  noise  over%  t95")
    for ctrl, variants in exp["variants"].items():
        for vname, sets in variants.items():
            rows = {"step": [], "sine": []}
            for f in sorted(glob.glob(str(root / sub / "*" / f"E0d_L0_{ctrl}_{vname}_*_r*"))):
                if "_retry" in f:
                    continue
                m, o = metrics(Path(f))
                if o["completed"]:
                    rows["step" if m["trajectory"].startswith("step") else "sine"].append(o)

            def ms(lst, k, fmt):
                v = np.array([o[k] for o in lst])
                return (fmt % (v.mean(), v.std())) if len(v) else "-"
            z, nz, mo, mt = model(ctrl, [f"{k}={v}" for k, v in (sets or {}).items()], pl)
            print(f"{ctrl + ' ' + vname:10s} {len(rows['step']):2d} | {ms(rows['step'], 'over', '%5.2f+-%4.2f'):>12s} "
                  f"{ms(rows['step'], 't95', '%.3f+-%.3f'):>13s} {ms(rows['step'], 'ess', '%.4f+-%.4f'):>15s} | "
                  f"{ms(rows['sine'], 'rmse', '%.4f+-%.4f'):>15s} | {ms(rows['sine'], 'hf', '%.3f+-%.3f'):>13s} "
                  f"{ms(rows['step'], 'hf', '%.3f+-%.3f'):>13s} || {z:.3f} {nz:.3f} {mo:5.1f} {mt:.3f}")


if __name__ == "__main__":
    main()
