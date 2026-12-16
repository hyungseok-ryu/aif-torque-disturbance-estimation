"""Figures that appear only in the response letter (analysis code, outside the code hash; added 2026-12-16).

fig_torque: torque command and measured torque in step tracking (reply to R3-13). For each controller the step trial
of E1 with the heavy payload that has the largest peak command; top row: torque command and torque-sensor signal
(unfiltered); bottom row: measured velocity (unfiltered). Also prints the peak command of every E1 / E4 trial group
and the number of samples at the torque limit.
-> material/revision/figure/response/figR_torque.pdf (.png). Needs the raw logs."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
import paper_figures as pf                      # style (rcParams), colours, panel labels
from analyze_all import NAME, ROOT, load

plt = pf.plt
FIG = Path(__file__).resolve().parents[2] / "material/revision/figure/response"
TITLE = {"C1": "Baseline", "C3": "NDOB-based", "C4": "AIF-based"}


def peaks():
    rows = []
    for f in sorted(ROOT.glob("2026*/E[14]_*")):
        mm = NAME.match(f.name)
        if not mm or mm.group(4):
            continue
        exp, ld, ctrl, var, traj, rep = mm.groups()
        if ctrl not in TITLE:
            continue
        p, meta, d = load(f)
        lim = float(p["rig"].get("tau_limit", 10.0)) if "rig" in p else 10.0
        rows.append({"trial": f.name, "path": str(f), "exp": exp, "load": ld, "ctrl": ctrl, "traj": traj,
                     "peak_cmd": float(np.max(np.abs(d["tau_ctrl"]))), "peak_motor": float(np.max(np.abs(d["tau_motor"]))),
                     "peak_vel": float(np.max(np.abs(d["dtheta"]))),
                     "n_at_limit": int(np.sum(np.abs(d["tau_motor"]) >= lim - 1e-9)), "limit": lim})
    return pd.DataFrame(rows)


def fig_torque():
    pk = peaks()
    pd.set_option("display.width", 200)
    print("peak |command| [N m] by experiment, trajectory, payload and controller (max over trials)")
    print(pk.groupby(["exp", "traj", "load", "ctrl"]).peak_cmd.max().unstack().round(2).to_string())
    print("largest command of all trials:", pk.loc[pk.peak_cmd.idxmax(), ["trial", "peak_cmd"]].to_dict(),
          "| largest applied torque:", round(pk.peak_motor.max(), 3),
          "| samples at the limit:", int(pk.n_at_limit.sum()), "| limit:", pk.limit.unique())
    sel = pk[(pk.exp == "E1") & (pk.traj == "step") & (pk.load == "L2")]
    fig, axs = plt.subplots(2, 3, figsize=(183 * pf.MM, 92 * pf.MM), sharex=True, sharey="row",
                            gridspec_kw=dict(hspace=0.12, wspace=0.08, height_ratios=[1.25, 1.0]))
    for j, c in enumerate(("C1", "C3", "C4")):
        r = sel[sel.ctrl == c].sort_values("peak_cmd").iloc[-1]
        p, meta, d = load(Path(r.path))
        t = d["t"]
        k = (t >= 0.8) & (t < 3.0)
        meas = -(d["sensor_raw"] - float(meta["sensor_zero"]))
        ax = axs[0, j]
        ax.plot(t[k], d["tau_ctrl"][k], color=pf.COL[c], lw=1.2, zorder=3)
        ax.plot(t[k], meas[k], color="black", lw=0.8, ls=(0, (4, 2)), zorder=4)
        ax.set_title(TITLE[c], fontweight="bold")
        ax = axs[1, j]
        ax.plot(t[k], d["dtheta"][k], color=pf.COL[c], lw=1.0)
        ax.set_xlabel("Time [s]")
        ax.set_xlim(0.8, 3.0)
        ax.set_xticks([1.0, 1.5, 2.0, 2.5])
        pf.label(ax, "abc"[j])
        print(f"{c}: {r.trial}  peak command {r.peak_cmd:.2f} N m, peak velocity {np.max(np.abs(d['dtheta'][k])):.2f} rad/s, "
              f"peak measured {np.max(np.abs(meas[k])):.2f} N m")
    axs[0, 0].set_ylabel("Torque [N$\\cdot$m]")
    axs[1, 0].set_ylabel("Velocity [rad/s]")
    fig.align_ylabels(axs[:, 0])
    pf.top_legend(fig, [plt.Line2D([], [], color="#7f7f7f", lw=3), plt.Line2D([], [], color="black", ls=(0, (4, 2)), lw=1.4)],
                  ["Torque command", "Measured torque (sensor)"], y=0.93)
    FIG.mkdir(parents=True, exist_ok=True)
    pf.place_labels(fig)
    fig.savefig(FIG / "figR_torque.pdf", bbox_inches="tight")
    fig.savefig(FIG / "figR_torque.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    fig_torque()
