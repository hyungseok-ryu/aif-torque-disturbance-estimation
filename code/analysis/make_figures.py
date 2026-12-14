#!/usr/bin/env python3
"""Figures of the re-run experiments (analysis code, outside the code hash).

  python3 code/analysis/make_figures.py      (after analyze_all.py and analyze_extra.py)
  -> data_r1/analysis/results/fig*.png

Colours: validated categorical slots 1-3 (C1 #257de0, C3/NDOB #f47230, C4/AIF #00b894; all-pairs CVD dE >= 12.6).
Orange and aqua are below 3:1 contrast on white, so every series also has its own marker / line style and a
direct label, and every number is in the result tables (07_results_analysis.md).
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analyze_all import OUT, ROOT, friction, load, lp, replay_aif_belief, replay_ndob  # noqa: E402

COL = {"C1": "#257de0", "C3": "#f47230", "C4": "#00b894"}
MRK = {"C1": "o", "C3": "s", "C4": "^"}
LAB = {"C1": "C1 baseline", "C3": "C3 NDOB", "C4": "C4 AIF"}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "savefig.dpi": 160, "lines.linewidth": 1.5})
M = pd.read_csv(OUT / "trial_metrics.csv")
E1 = M[M.exp == "E1"]


def trial(name):
    return next(ROOT.glob(f"2026*/{name}"))


def fig_e1():
    panels = [("sine", "rmse", "sine position RMSE [rad]", True), ("sine", "vel_rmse", "sine velocity RMSE [rad/s]", False),
              ("sine", "hf_tau", "sine torque > 10 Hz [N·m]", False), ("step", "e_ss", "step e_ss [rad]", True),
              ("step", "iae", "step IAE [rad·s]", False), ("step", "hf_tau", "step torque > 10 Hz [N·m]", False)]
    fig, axs = plt.subplots(2, 3, figsize=(10, 5.6))
    rng = np.random.default_rng(0)
    for ax, (tr, k, title, logy) in zip(axs.flat, panels):
        for j, c in enumerate(("C1", "C3", "C4")):
            for i, ld in enumerate(("L0", "L1", "L2")):
                v = E1[(E1.traj == tr) & (E1.ctrl == c) & (E1.load == ld)][k].dropna()
                x = i + (j - 1) * 0.25
                ax.scatter(x + rng.uniform(-0.05, 0.05, len(v)), v, s=9, facecolors="none", edgecolors=COL[c],
                           marker=MRK[c], linewidths=0.7, alpha=0.8)
                ax.scatter([x], [v.mean()], s=42, color=COL[c], marker=MRK[c], edgecolors="white", linewidths=1.0,
                           zorder=3, label=LAB[c] if (i == 0 and ax is axs.flat[0]) else None)
        ax.set_xticks([0, 1, 2], ["L0", "L1", "L2"])
        ax.set_title(title, fontsize=9, color=TXT, loc="left")
        if logy:
            ax.set_yscale("log")
        ax.grid(axis="x", visible=False)
    fig.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, 0.005, "E1: 10 trials per cell (hollow), mean (filled). Load L0 none, L1 +0.60 N·m, L2 +1.10 N·m payload "
             "gravity. Sine: cycles 3-4; step: 2 s window.", ha="center", color=TXT2, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(OUT / "fig1_e1_metrics.png")
    plt.close(fig)


def fig_tradeoff():
    v = M[(M.traj == "sine") & (M.load == "L1") & M.exp.isin(["E1", "E2", "E3"])]
    g = v.groupby(["exp", "ctrl", "variant"]).agg(rmse=("rmse", "mean"), hf=("hf_tau", "mean")).reset_index()
    pts = {}
    for _, r in g.iterrows():
        key = (r.ctrl, r.variant if r.exp != "E1" else "E1")
        pts[key] = (r.hf, r.rmse)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ndob = [("C1", "E1", "X⁻¹ = 0 (C1)"), ("C3", "X0.5", "X⁻¹ 0.5"), ("C3", "E1", "X⁻¹ 1.0 (E1)"),
            ("C3", "X1.5", "X⁻¹ 1.5"), ("C3", "X2.5", "X⁻¹ 2.5 (Table 1)")]
    aif_k = [("C4", "ka0.1", "κ_a 0.1"), ("C4", "E1", "κ_a 0.2, π_v0 e⁴ (E1)"), ("C4", "ka0.4", "κ_a 0.4")]
    aif_p = [("C4", "pv3", "π_v0 e³"), ("C4", "E1", None), ("C4", "pv5", "π_v0 e⁵")]
    xs, ys = zip(*[pts[(c, k)] for c, k, _ in ndob])
    ax.plot(xs, ys, color=COL["C3"], marker=MRK["C3"], ms=6, label="NDOB: X⁻¹ (C3, E1 + E2)")
    ax.scatter(*pts[("C1", "E1")], color=COL["C1"], marker=MRK["C1"], s=50, zorder=3, label="C1 baseline (E1)")
    xs, ys = zip(*[pts[(c, k)] for c, k, _ in aif_p])
    ax.plot(xs, ys, color=COL["C4"], marker=MRK["C4"], ms=7, ls="--", mfc="white", label="AIF: π_v0 (E3)")
    xs, ys = zip(*[pts[(c, k)] for c, k, _ in aif_k])
    ax.plot(xs, ys, color=COL["C4"], marker=MRK["C4"], ms=7, label="AIF: κ_a (C4, E1 + E3)")
    t1 = pts[("C4", "T1")]
    ax.scatter(*t1, color=COL["C4"], marker="X", s=60, zorder=3, label="AIF Table 1 (κ_a 0.4, π_v0 e²)")
    for c, k, txt in ndob + aif_k + aif_p + [("C4", "T1", "Table 1")]:
        if txt:
            x, y = pts[(c, k)]
            ax.annotate(txt, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=7.5, color=TXT)
    ax.set_xscale("log")
    ax.set_yscale("log")
    from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
    for axis, ticks in ((ax.xaxis, [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]), (ax.yaxis, [0.004, 0.006, 0.01, 0.02, 0.04, 0.08])):
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(ScalarFormatter())
        axis.set_minor_locator(NullLocator())
    ax.set_xlabel("torque above 10 Hz [N·m rms]  (smoothness: lower is better)")
    ax.set_ylabel("sine position RMSE [rad]  (lower is better)")
    ax.set_title("L1 sine: accuracy vs. control-signal smoothness (means of 3-10 trials)", fontsize=9, loc="left")
    ax.legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_tradeoff_L1_sine.png")
    plt.close(fig)


def estimates(folder):
    p, meta, d = load(folder)
    dt = 1.0 / p["rig"]["control_hz"]
    m = p["model"]
    Mh = m["m1"] * m["L"] ** 2 / 3
    t, th = d["t"], d["theta"]
    ddth = np.gradient(lp(d["dtheta"]), t)
    G = m["m1"] * m["g"] * m["c"] * np.sin(th)
    r3 = lp(d["tau_ctrl"] - G) - Mh * ddth
    estN = replay_ndob(p, d, dt)
    muv, mux1 = replay_aif_belief(p, d, dt)
    FN = friction(d["dtheta_d"], p["friction"])
    FA = friction(mux1, p["friction"])
    estA = d["tau_ctrl"] - muv
    return t, r3, lp(estN + FN), lp(estA + FA), lp(estA + FA - Mh * ddth), d


def fig_estimates():
    fig, axs = plt.subplots(2, 1, figsize=(9, 6.2))
    cases = [("E1_L1_C3_sine_r05", (16.0, 24.0), "L1 sine, C3 run r05 (both estimators replayed on the same run)"),
             ("E1_L2_C4_step_r05", (0.8, 3.0), "L2 step, C4 run r05 (both estimators replayed on the same run)")]
    for ax, (name, (a, b), title) in zip(axs, cases):
        t, r3, eN, eA, eAc, _ = estimates(trial(name))
        k = (t >= a) & (t < b)
        ax.plot(t[k], r3[k], color=TXT, lw=2.4, alpha=0.35, label=r"reference R3 $= \tau - \hat M\ddot\theta - \hat G(\theta)$")
        ax.plot(t[k], eN[k], color=COL["C3"], lw=1.4, label=r"NDOB  $\hat\tau_d + \hat F(\dot\theta_d)$")
        ax.plot(t[k], eA[k], color=COL["C4"], lw=1.2, ls="--", label=r"AIF  $a - \mu_v + \hat F(\mu_x^\prime)$")
        ax.plot(t[k], eAc[k], color=COL["C4"], lw=1.4, label=r"AIF $-\ \hat M\ddot\theta$ (offline correction)")
        ax.set_xlim(a, b)
        ax.set_ylabel("torque [N·m]")
        ax.set_title(title, fontsize=9, loc="left")
    axs[0].legend(fontsize=7.5, ncol=2, loc="lower left")
    axs[1].set_xlabel("time [s]")
    fig.text(0.5, 0.005, "All signals 6 Hz zero-phase filtered once. Friction terms: each estimator's own F̂ argument.",
             ha="center", color=TXT2, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(OUT / "fig3_estimates.png")
    plt.close(fig)


def fig_e4():
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), gridspec_kw={"width_ratios": [2.2, 1, 1]})
    runs = {c: sorted(ROOT.glob(f"2026*/E4_L0_{c}_hold_r*")) for c in ("C1", "C3", "C4")}
    for c, fs in runs.items():
        es = []
        for f in fs:
            _, _, d = load(f)
            es.append(d["theta_d"] - d["theta"])
        t = d["t"]
        axs[0].plot(t, np.mean(es, axis=0), color=COL[c], lw=1.2, label=LAB[c])
    axs[0].axvspan(5, 10, color=GRID, alpha=0.6, lw=0)
    axs[0].axvspan(15, 25, color=GRID, alpha=0.3, lw=0)
    axs[0].text(7.5, 0.03, "d_inj +1 N·m step", ha="center", fontsize=7.5, color=TXT2)
    axs[0].text(20, 0.03, "d_inj 0.5 sin(πt) N·m", ha="center", fontsize=7.5, color=TXT2)
    axs[0].set_ylim(-0.16, 0.045)
    axs[0].set_xlim(3, 28)
    axs[0].set_xlabel("time [s]")
    axs[0].set_ylabel("tracking error θ_d − θ [rad]")
    axs[0].set_title("E4 (L0): tracking error, mean of 3 runs", fontsize=9, loc="left")
    axs[0].legend(fontsize=7.5, loc="center left", bbox_to_anchor=(0.0, 0.55))
    for ax, c in zip(axs[1:], ("C3", "C4")):
        dN, dA, dR = [], [], []
        for f in runs[c]:
            t, r3, eN, eA, _, d = estimates(f)
            b = (t >= 4.0) & (t < 5.0)
            dN.append(eN - eN[b].mean())
            dA.append(eA - eA[b].mean())
            dR.append(r3 - r3[b].mean())
        k = (t >= 4.8) & (t < 7.0)
        ax.plot(t[k], np.mean(dR, axis=0)[k], color=TXT, lw=2.4, alpha=0.35, label="R3 residual")
        ax.plot(t[k], -d["d_inj"][k], color=TXT2, lw=0.9, ls=":", label="−d_inj alone")
        ax.plot(t[k], np.mean(dN, axis=0)[k], color=COL["C3"], label="NDOB")
        ax.plot(t[k], np.mean(dA, axis=0)[k], color=COL["C4"], ls="--", label="AIF")
        ax.set_title(f"estimate change, {c} runs", fontsize=9, loc="left")
        ax.set_xlabel("time [s]")
    axs[1].set_ylabel("Δ estimate [N·m]")
    axs[1].legend(fontsize=7.5, loc="upper right")
    fig.text(0.5, 0.005, "Estimate panels: change from the 4-5 s mean, each estimator with its own F̂ term, mean of 3 runs. "
             "The residual exceeds −1 N·m because the push reverses the static friction that held the link before 5 s.",
             ha="center", color=TXT2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "fig4_e4.png")
    plt.close(fig)


def fig_friction():
    fb = pd.read_csv(OUT / "E1_friction_bins.csv")
    fb["vc"] = fb.sign * (fb.v_lo + fb.v_hi) / 2
    reg = pd.read_csv(OUT / "E1_regression.csv")
    p, _, _ = load(trial("E1_L1_C4_sine_r01"))
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    vv = np.linspace(-0.85, 0.85, 400)
    ax.plot(vv, friction(vv, p["friction"]), color=TXT2, ls="--", lw=1.4, label=r"model $\hat F(\dot\theta)$ (Table 1 values, ramp)")
    for ld, mk in (("L0", "o"), ("L1", "s"), ("L2", "^")):
        g = fb[fb.load == ld].groupby("vc").cmd_minus_meas.agg(["mean", "std"])
        ax.errorbar(g.index + {"L0": -0.012, "L1": 0, "L2": 0.012}[ld], g["mean"], g["std"], fmt=mk, ms=5,
                    color=TXT, mfc="white" if ld != "L1" else TXT, lw=0.8, capsize=2,
                    label=f"command − sensor, {ld} (mean ± SD of 30 runs)")
    ax.axhline(0, color=TXT2, lw=0.6)
    sfc = reg.sensor_Fc.mean()
    ax.text(-0.85, 0.12, f"sensor (link side) Coulomb term\nfrom the regression: {sfc:+.3f} N·m", fontsize=7.5, color=TXT2)
    ax.set_xlabel(r"velocity $\dot\theta$ [rad/s] (6 Hz filtered, sine evaluation window)")
    ax.set_ylabel("torque [N·m]")
    ax.set_title("Actuator friction seen by the drive vs. the model (E1 sine, all controllers)", fontsize=9, loc="left")
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig5_friction.png")
    plt.close(fig)


def fig_step_torque():
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for c in ("C1", "C3", "C4"):
        cmd, mea = [], []
        for f in sorted(ROOT.glob(f"2026*/E1_L2_{c}_step_r*")):
            _, meta, d = load(f)
            cmd.append(lp(d["tau_motor"]))
            mea.append(lp(-(d["sensor_raw"] - float(meta["sensor_zero"]))))
        t = d["t"]
        k = (t >= 0.8) & (t < 3.5)
        for ax, x in zip(axs, (cmd, mea)):
            mu, sd = np.mean(x, axis=0), np.std(x, axis=0, ddof=1)
            ax.plot(t[k], mu[k], color=COL[c], label=LAB[c], ls={"C1": "-", "C3": "-", "C4": "--"}[c])
            ax.fill_between(t[k], (mu - sd)[k], (mu + sd)[k], color=COL[c], alpha=0.2, lw=0)
    axs[0].set_title("L2 step: command torque (mean ± SD, 10 runs, 6 Hz)", fontsize=9, loc="left")
    axs[1].set_title("L2 step: sensor torque (link side)", fontsize=9, loc="left")
    axs[0].set_ylabel("torque [N·m]")
    for ax in axs:
        ax.set_xlabel("time [s]")
    axs[0].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig6_step_torque_L2.png")
    plt.close(fig)


if __name__ == "__main__":
    for f in (fig_e1, fig_tradeoff, fig_estimates, fig_e4, fig_friction, fig_step_torque):
        f()
        print(f.__name__, "ok")
