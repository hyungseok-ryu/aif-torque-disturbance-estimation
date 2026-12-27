#!/usr/bin/env python3
"""Result figures of the revised manuscript (analysis code, outside the code hash; 2026-12-08).

  cd code/analysis && python3 paper_figures.py [fig_estimates fig_conditions fig_e4 fig_control fig_tradeoff]
  -> material/revision/figure/fig2_estimates.pdf ... fig6_tradeoff.pdf  (+ .png previews)

Style follows the authors' first-submission figures: Times-type serif (Liberation Serif, metric-compatible with
Times New Roman; STIX for mathematics), bold axis labels with units in brackets, boxed axes with inward ticks, light
dashed grid, panel labels (a), (b), ... centred below each panel, reference drawn as a black dashed line, colours
baseline blue / NDOB green / AIF red. The green is #009e73 instead of the first submission's #2ca02c: the red-green
pair of the first submission fails colour-vision-deficiency separation (deutan dE 3.9); this one passes (9.3).
Representative trials are chosen by a fixed rule, not by eye: within the cell, the trial whose NDOB estimate RMSE
(R3) is the median. Needs the CSVs of analyze_all.py, analyze_estimation.py, estimation_conditions.py,
linear_analysis.py and robustness_analysis.py.
"""
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from analyze_all import OUT, ROOT, friction, load, lp, replay_aif_belief, replay_ndob  # noqa: E402

FIG = (Path(__file__).resolve().parents[2] / "material/revision/figure")
COL = {"C1": "#1f77b4", "C3": "#009e73", "C4": "#d62728"}
NAMES = {"C1": "Baseline", "C3": "NDOB", "C4": "AIF"}
MRK = {"C1": "s", "C3": "o", "C4": "D"}
SHADE = "#e9e9e9"
MM = 1 / 25.4
LOADS = ("L0", "L1", "L2")
LOADNAME = {"L0": "w/o payload", "L1": "Light payload", "L2": "Heavy payload"}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Nimbus Roman", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8.5, "axes.labelweight": "bold",
    "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 8,
    "axes.linewidth": 0.7, "axes.edgecolor": "black", "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "axes.grid": True, "grid.color": "#c8c8c8",
    "grid.linestyle": "--", "grid.linewidth": 0.45, "legend.frameon": False, "lines.linewidth": 1.3,
    "savefig.dpi": 300, "pdf.fonttype": 42, "errorbar.capsize": 2.5})


_LABELS = []


def label(ax, letter, y=None):
    """Panel label (a), (b), ... centred below the panel; placed in save() once the layout is final."""
    _LABELS.append((ax, letter))


def place_labels(fig, pad_pt=4.0):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    for ax, letter in _LABELS:
        y0 = inv.transform((0, ax.get_tightbbox(r).y0))[1] - pad_pt / 72 / fig.get_figheight()
        pos = ax.get_position()
        fig.text((pos.x0 + pos.x1) / 2, y0, f"({letter})", ha="center", va="top", fontsize=9, fontweight="bold")
    _LABELS.clear()


def milli(ax):
    """Values are plotted in units of 1e-3 rad: unit [rad] in the label and a x10^-3 multiplier above the axis
    (same place and size as matplotlib's offset text; works on log axes too)."""
    ax.text(0.0, 1.01, r"$\times 10^{-3}$", transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5)


def plain_log_ticks(ax, axis, ticks):
    """Log axis with plain-number tick labels (0.05, 0.1, 0.2 ...) instead of powers of ten."""
    from matplotlib.ticker import FixedLocator, NullFormatter
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(FixedLocator(ticks))
    a.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def top_legend(fig, handles, labels, y=1.0, ncol=None):
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol or len(labels),
               handlelength=2.2, columnspacing=1.6, prop={"weight": "bold", "size": 8})


def save(fig, name):
    place_labels(fig)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def median_trial(exp, traj, load_, run):
    ee = pd.read_csv(OUT / "E_estimators.csv")
    g = ee[(ee.exp == exp) & (ee.traj == traj) & (ee.load == load_) & (ee.run == run)].sort_values("rmse_N")
    return sorted(ROOT.glob(f"2026*/{g.iloc[(len(g) - 1) // 2].trial}"))[0]


def series(folder):
    """R3 reference and the friction-neutral NDOB and AIF estimates (6 Hz zero-phase, as in the evaluation)."""
    p, meta, d = load(folder)
    dt = 1.0 / p["rig"]["control_hz"]
    m, fr = p["model"], p["friction"]
    M = m["m1"] * m["L"] ** 2 / 3
    t, th = d["t"], d["theta"]
    acc = np.gradient(lp(d["dtheta"]), t)
    r3 = lp(d["tau_ctrl"] - m["m1"] * m["g"] * m["c"] * np.sin(th)) - M * acc
    estN = lp(replay_ndob(p, d, dt) + friction(d["dtheta_d"], fr))
    muv, mux1 = replay_aif_belief(p, d, dt)
    estA = lp(d["tau_ctrl"] - muv + friction(mux1, fr))
    return dict(t=t, r3=r3, N=estN, A=estA, acc=acc, e=th - d["theta_d"], dinj=d.get("d_inj"))


def shade_acc(ax, t, acc, thr=0.5):
    """Grey background where |theta''| >= thr."""
    hi = np.abs(acc) >= thr
    edges = np.flatnonzero(np.diff(np.r_[0, hi.astype(int), 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        ax.axvspan(t[a], t[min(b, len(t) - 1)], color=SHADE, lw=0, zorder=0)


def est_lines(ax, s, k, ref=True):
    if ref:
        ax.plot(s["t"][k], s["r3"][k], color="black", ls=(0, (4, 2)), lw=1.1, zorder=4)
    ax.plot(s["t"][k], s["N"][k], color=COL["C3"], lw=1.3, zorder=3)
    ax.plot(s["t"][k], s["A"][k], color=COL["C4"], lw=1.3, zorder=3)


def est_handles(extra=()):
    h = [plt.Line2D([], [], color="black", ls=(0, (4, 2)), lw=1.4),
         plt.Line2D([], [], color=COL["C3"], lw=3), plt.Line2D([], [], color=COL["C4"], lw=3)]
    lab = ["Reference", "NDOB", "AIF"]
    for hh, ll in extra:
        h.append(hh)
        lab.append(ll)
    return h, lab


# ---------------------------------------------------------------- Fig. 2: estimates on the same run
def fig_estimates():
    runs = [(series(median_trial("E1", "sine", "L2", "C3")), (16.0, 24.0), "Sinusoidal tracking, heavy payload"),
            (series(median_trial("E1", "step", "L2", "C3")), (0.9, 2.2), "Step tracking, heavy payload")]
    fig, axs = plt.subplots(2, 2, figsize=(183 * MM, 95 * MM), sharex="col",
                            gridspec_kw={"height_ratios": [1.7, 1], "hspace": 0.06, "wspace": 0.2})
    for j, (s, (a, b), title) in enumerate(runs):
        k = (s["t"] >= a) & (s["t"] < b)
        for i in range(2):
            shade_acc(axs[i, j], s["t"][k], s["acc"][k])
        est_lines(axs[0, j], s, k)
        axs[0, j].set_title(title, fontweight="bold")
        axs[0, j].tick_params(labelbottom=False)
        ax = axs[1, j]
        ax.axhline(0, color="black", lw=0.6, zorder=2)
        ax.plot(s["t"][k], (s["N"] - s["r3"])[k], color=COL["C3"], lw=1.2, zorder=3)
        ax.plot(s["t"][k], (s["A"] - s["r3"])[k], color=COL["C4"], lw=1.2, zorder=3)
        ax.set_xlabel("Time [s]")
        ax.set_xlim(a, b)
        label(ax, "ab"[j])
    axs[1, 0].set_ylim(-0.11, 0.11)
    axs[1, 0].set_yticks([-0.1, -0.05, 0, 0.05, 0.1])
    axs[1, 1].set_yticks([-0.5, 0, 0.5, 1.0])
    axs[0, 0].set_ylabel("Disturbance [N$\\cdot$m]")
    axs[1, 0].set_ylabel("Error [N$\\cdot$m]")
    top_legend(fig, *est_handles([(Patch(color=SHADE), r"$|\ddot{\theta}|\geq 0.5$ rad/s$^2$")]), y=0.95)
    fig.align_ylabels(axs[:, 0])
    save(fig, "fig2_estimates")


# ---------------------------------------------------------------- Fig. 3: when is the AIF estimate accurate
def fig_conditions():
    df = pd.read_csv(OUT / "E_conditions_acc.csv")
    los = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    fig, axs = plt.subplots(1, 3, figsize=(183 * MM, 62 * MM), gridspec_kw={"wspace": 0.34})
    # the inertia-corrected read-out (rmse_Ac) is not shown: it equals an inverse-dynamics residual of the same
    # bandwidth (07 section 14.2), so it is not an AIF-specific result; panel (c) already shows the mechanism
    series_ = (("rmse_N", "C3", "o", "-", "NDOB"), ("rmse_A", "C4", "D", "-", "AIF"))
    for j, traj in enumerate(("sine", "step")):
        ax = axs[j]
        g = df[df.traj == traj]
        xs, rows = [], []
        for i, lo in enumerate(los):
            b_ = g[g.lo == lo].dropna(subset=["rmse_N", "rmse_A"])
            if len(b_) >= 10:
                xs.append(i)
                rows.append(b_)
        ax.axvspan(-0.5, 1.5, color=SHADE, lw=0, zorder=0)
        for n, (key, c, mk, ls, lab) in enumerate(series_):
            med = np.array([r[key].median() for r in rows])
            lo_ = med - np.array([r[key].quantile(0.25) for r in rows])
            hi_ = np.array([r[key].quantile(0.75) for r in rows]) - med
            ax.errorbar(np.array(xs) + (n - 0.5) * 0.17, med, yerr=[lo_, hi_], color=COL[c], marker=mk, ms=4,
                        mfc=COL[c], mec=COL[c], ls=ls, lw=1.2, elinewidth=0.8)
        ax.set_yscale("log")
        # bins sit between ticks; ticks mark the bin edges
        ne = min(len(xs), len(los) - 1)          # the last step bin (>= 16) has no upper edge
        ax.set_xticks(np.arange(ne) + 0.5)
        ax.set_xticklabels([f"{e:g}" for e in los[1:ne + 1]])
        ax.tick_params(axis="x", which="minor", top=False, bottom=False)
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-0.5, max(xs) + 0.5)
        ax.set_xlabel(r"$|\ddot{\theta}|$ [rad/s$^2$]")
        ax.set_title("Sinusoidal tracking" if traj == "sine" else "Step tracking", fontweight="bold")
        label(ax, "ab"[j])
    plain_log_ticks(axs[0], "y", [0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
    plain_log_ticks(axs[1], "y", [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2])
    axs[0].set_ylabel("Estimation RMSE [N$\\cdot$m]")
    ee = pd.read_csv(OUT / "E_estimators.csv")
    tm = pd.read_csv(OUT / "trial_metrics.csv", keep_default_na=False, na_values=[""])
    mg = ee[(ee.exp == "E1") & (ee.run == "C4")].merge(tm[["trial", "Mhat_ddth_rms"]], on="trial")
    ax = axs[2]
    lim = [0.015, 1.0]
    ax.plot(lim, lim, color="black", lw=0.8, ls=(0, (4, 2)), zorder=2)
    for key, c in (("rmse_N", "C3"), ("rmse_A", "C4")):
        ax.scatter(mg.Mhat_ddth_rms.to_numpy(), mg[key].to_numpy(), s=13, marker=MRK[c], color=COL[c],
                   edgecolors="white", linewidths=0.3, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    plain_log_ticks(ax, "x", [0.02, 0.05, 0.1, 0.2, 0.5, 1])
    plain_log_ticks(ax, "y", [0.02, 0.05, 0.1, 0.2, 0.5, 1])
    p0, p1 = ax.transData.transform([(0.1, 0.1), (0.5, 0.5)])
    ang = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
    ax.text(0.085, 0.125, "1 : 1", rotation=ang, rotation_mode="anchor", fontsize=7.5)
    ax.text(0.042, 0.024, "sinusoidal", fontsize=7.5, ha="center", va="top")
    ax.text(0.55, 0.035, "step", fontsize=7.5, ha="center", va="top")
    ax.set_xlabel(r"RMS of $\hat{M}\ddot{\theta}$ [N$\cdot$m]")
    ax.set_ylabel("Estimation RMSE [N$\\cdot$m]")
    ax.set_title("Error vs inertial torque", fontweight="bold")
    label(ax, "c")
    h = [plt.Line2D([], [], color=COL[c], marker=mk, ms=4, ls=ls, lw=1.4)
         for key, c, mk, ls, _ in series_] + [Patch(color=SHADE)]
    top_legend(fig, h, [s_[4] for s_ in series_] + ["AIF more accurate"], y=0.97)
    save(fig, "fig3_conditions")


# ---------------------------------------------------------------- Fig. 4: injected disturbance (E4)
def fig_e4():
    s = series(median_trial("E4", "hold", "L0", "C3"))
    ph = pd.read_csv(OUT / "E4_phases.csv")
    lagN, lagA = ph[ph.run == "C3"].lag_ms_N.mean(), ph[ph.run == "C3"].lag_ms_A.mean()
    fig = plt.figure(figsize=(183 * MM, 135 * MM))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.1, 1.1, 0.9], hspace=0.95, wspace=0.2)
    ax = fig.add_subplot(gs[0, :])
    k = (s["t"] >= 2.5) & (s["t"] < 28.0)
    ax.plot(s["t"][k], -s["dinj"][k], color="#7f7f7f", lw=1.0, zorder=2)
    est_lines(ax, s, k)
    ax.set_xlim(2.5, 28)
    ax.set_ylabel("Disturbance [N$\\cdot$m]")
    ax.set_xlabel("Time [s]")
    ax.set_title("Injected step (5–10 s) and 0.5 Hz sinusoid (15–25 s), NDOB run", fontweight="bold")
    label(ax, "a")
    for j, ((a, b), title) in enumerate((((4.9, 5.4), "Step onset"), ((16.0, 18.0), "Sinusoid"))):
        ax = fig.add_subplot(gs[1, j])
        k = (s["t"] >= a) & (s["t"] < b)
        est_lines(ax, s, k)
        ax.set_xlim(a, b)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Disturbance [N$\\cdot$m]" if j == 0 else "")
        ax.set_xlabel("Time [s]")
        label(ax, "bc"[j])
    ax.set_ylim(-0.48, 0.45)
    ax.text(0.97, 0.06, f"Lag at 0.5 Hz\nNDOB {lagN:.0f} ms\nAIF {lagA:.0f} ms", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.5, linespacing=1.3,
            bbox=dict(boxstyle="square,pad=0.35", fc="white", ec="black", lw=0.6))
    ax = fig.add_subplot(gs[2, :])
    for run in ("C3", "C4"):
        q = series(median_trial("E4", "hold", "L0", run))
        k = (q["t"] >= 2.5) & (q["t"] < 28.0)
        ax.plot(q["t"][k], q["e"][k] * 1e3, color=COL[run], lw=1.1)
    ax.set_xlim(2.5, 28)
    ax.set_yticks([-25, 0, 25, 50])
    ax.set_ylabel("Tracking error [rad]")
    milli(ax)
    ax.set_xlabel("Time [s]")
    ax.set_title("Position error, NDOB and AIF runs", fontweight="bold")
    label(ax, "d")
    fig.align_ylabels([fig.axes[0], fig.axes[1], ax])
    top_legend(fig, *est_handles([(plt.Line2D([], [], color="#7f7f7f", lw=1.4), r"$-d_{\mathrm{inj}}$ (injected)")]),
               y=0.925)
    save(fig, "fig4_injected")


# ---------------------------------------------------------------- Fig. 5: control context
def bars(ax, df, metric, scale=1.0, fmt="{:.1f}"):
    w = 0.26
    for j, c in enumerate(("C1", "C3", "C4")):
        m_ = np.array([df[(df.load == ld) & (df.ctrl == c)][metric].mean() * scale for ld in LOADS])
        s_ = np.array([df[(df.load == ld) & (df.ctrl == c)][metric].std() * scale for ld in LOADS])
        x = np.arange(3) + (j - 1) * w
        ax.bar(x, m_, w * 0.92, yerr=s_, color=COL[c], edgecolor="black", linewidth=0.6, zorder=3,
               error_kw={"elinewidth": 0.8, "capsize": 2, "zorder": 4})
        for xi, mi, si in zip(x, m_, s_):
            ax.annotate(fmt.format(mi), (xi, mi + si), xytext=(0, 1.5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=6.3, zorder=5)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["None", "Light", "Heavy"])
    ax.set_xlabel("Payload")
    ax.tick_params(axis="x", which="both", top=False, bottom=False)
    ax.grid(axis="x", visible=False)


def fig_control():
    tm = pd.read_csv(OUT / "trial_metrics.csv", keep_default_na=False, na_values=[""])
    e1 = tm[(tm.exp == "E1") & tm.ctrl.isin(["C1", "C3", "C4"]) & (tm.traj == "sine")]
    fig, axs = plt.subplots(1, 3, figsize=(183 * MM, 62 * MM), gridspec_kw={"wspace": 0.36})
    bars(axs[0], e1, "rmse", 1e3)
    axs[0].set_ylabel("Position RMSE [rad]")
    milli(axs[0])
    axs[0].set_ylim(0, 150)
    axs[0].set_title("Tracking error", fontweight="bold")
    label(axs[0], "a")
    bars(axs[1], e1, "hf_tau", 1.0, "{:.3f}")
    axs[1].set_ylabel("Torque above 10 Hz [N$\\cdot$m]")
    axs[1].set_ylim(0, 0.23)
    axs[1].set_title("High-frequency torque", fontweight="bold")
    label(axs[1], "b")
    ax = axs[2]
    from linear_analysis import AIF, equiv
    p0 = yaml.safe_load(open(AIF / "config" / "params.yaml"))
    f = np.logspace(math.log10(0.05), math.log10(240), 400)
    for c in ("C1", "C3", "C4"):
        ke, _ = equiv(p0, c, 0.0, f)
        ax.plot(f, np.abs(ke), color=COL[c], lw=1.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.05, 240)
    plain_log_ticks(ax, "x", [0.1, 1, 10, 100])
    plain_log_ticks(ax, "y", [1, 10, 100, 1000])
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("Equivalent feedback gain [N$\\cdot$m/rad]")
    ax.set_title("Controller gain (model)", fontweight="bold")
    label(ax, "c")
    h = [Patch(facecolor=COL[c], edgecolor="black", lw=0.6) for c in ("C1", "C3", "C4")]
    top_legend(fig, h, [NAMES[c] for c in ("C1", "C3", "C4")], y=0.97)
    save(fig, "fig5_control")


# ---------------------------------------------------------------- Fig. 6: accuracy-smoothness trade-off
def fig_tradeoff():
    tm = pd.read_csv(OUT / "trial_metrics.csv", keep_default_na=False, na_values=[""])
    q = tm[(tm.load == "L1") & (tm.traj == "sine")]
    fig, axs = plt.subplots(1, 2, figsize=(183 * MM, 72 * MM), gridspec_kw={"wspace": 0.24})
    ax = axs[0]
    # (exp, variant, value, label offset in points)
    pts = {"C1": [("E1", "base", None, None)],
           "C3": [("E2", "X0.5", 0.5, (0, 6)), ("E1", "base", 1.0, (5, 3)), ("E2", "X1.5", 1.5, (0, -6)),
                  ("E2", "X2.5", 2.5, (0, 6))],
           "C4": [("E3", "ka0.1", 0.1, (6, 2)), ("E1", "base", 0.2, (6, 2)), ("E3", "ka0.4", 0.4, (-4, -3))]}
    for c, lst in pts.items():
        xs, ys = [], []
        for exp, var, val, off in lst:
            r = q[(q.exp == exp) & (q.ctrl == c) & (q.variant == var)]
            xs.append(r.hf_tau.mean())
            ys.append(r.rmse.mean() * 1e3)
            if val is not None:
                sym = r"$X^{-1}$ = " if c == "C3" else r"$\kappa_a$ = "
                ha = "center" if off[0] == 0 else ("right" if off[0] < 0 else "left")
                ax.annotate(f"{sym}{val:g}", (xs[-1], ys[-1]), xytext=off, textcoords="offset points", fontsize=7,
                            ha=ha, va="bottom" if off[1] > 0 else "top")
        ax.plot(xs, ys, color=COL[c], marker=MRK[c], ms=5.5, mec="black", mew=0.5, lw=1.3 if c != "C1" else 0,
                zorder=3)
    for var, lab, dy in (("pv3", r"$\pi_{v,0} = e^3$", 4), ("pv5", r"$\pi_{v,0} = e^5$", -4),
                         ("T1", r"$\kappa_a$ = 0.4, $\pi_{v,0} = e^2$", 4)):
        r = q[(q.exp == "E3") & (q.variant == var)]
        ax.scatter(r.hf_tau.mean(), r.rmse.mean() * 1e3, marker=MRK["C4"], s=26, facecolors="white",
                   edgecolors=COL["C4"], linewidths=1.1, zorder=3)
        left = var == "pv5"
        ax.annotate(lab, (r.hf_tau.mean(), r.rmse.mean() * 1e3), xytext=(-6 if left else 6, dy),
                    textcoords="offset points", fontsize=7, ha="right" if left else "left",
                    va="bottom" if dy > 0 else "top")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.012, 1.1)
    ax.set_ylim(2.8, 120)
    plain_log_ticks(ax, "x", [0.02, 0.05, 0.1, 0.2, 0.5])
    plain_log_ticks(ax, "y", [5, 10, 20, 50, 100])
    ax.set_xlabel("Torque above 10 Hz [N$\\cdot$m]")
    ax.set_ylabel("Position RMSE [rad]")
    milli(ax)
    ax.set_title("Experiment", fontweight="bold")
    label(ax, "a")
    ax = axs[1]
    fr = pd.read_csv(OUT / "lin_front_L1.csv")
    for c, pref in (("C3", "X_inv"), ("C4", "kappa_a")):
        r = fr[(fr.ctrl == c) & fr.setting.str.startswith(pref)]
        ax.plot(r.noise_torque.to_numpy(), r.rmse_per_rad.to_numpy() * 0.1 * 1e3, color=COL[c], marker=MRK[c],
                ms=4.5, mec="black", mew=0.4, lw=1.3)
    r = fr[fr.ctrl == "C1"]
    ax.scatter(r.noise_torque.to_numpy(), r.rmse_per_rad.to_numpy() * 0.1 * 1e3, marker=MRK["C1"], s=30,
               color=COL["C1"], edgecolors="black", linewidths=0.5, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    plain_log_ticks(ax, "x", [0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
    plain_log_ticks(ax, "y", [0.2, 0.5, 1, 2, 5, 10])
    ax.set_xlabel(r"Torque noise [N$\cdot$m] ($\sigma_{\dot{\theta}}$ = 0.05 rad/s)")
    ax.set_ylabel("Position RMSE [rad]")
    milli(ax)
    ax.set_title("Linear model", fontweight="bold")
    label(ax, "b")
    h = [plt.Line2D([], [], color=COL[c], marker=MRK[c], ms=5, mec="black", mew=0.5, lw=1.4 if c != "C1" else 0)
         for c in ("C1", "C3", "C4")]
    h.append(plt.Line2D([], [], color=COL["C4"], marker=MRK["C4"], ms=5, mfc="white", mew=1.0, lw=0))
    top_legend(fig, h, ["Baseline", r"NDOB ($X^{-1}$ varied)", r"AIF ($\kappa_a$ varied)", r"AIF ($\pi_{v,0}$ varied)"],
               y=0.97)
    save(fig, "fig6_tradeoff")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    sel = sys.argv[1:]
    for f in (fig_estimates, fig_conditions, fig_e4, fig_control, fig_tradeoff):
        if sel and f.__name__ not in sel:
            continue
        f()
        print(f.__name__, "done", flush=True)


if __name__ == "__main__":
    main()
