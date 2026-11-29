"""
make_report_figures.py - the two report figures that are not produced by the main script:
  fig4_sensitivity.png        sensitivity of the cruise point to each input (one at a time)
  fig5_code_vs_enginesim.png  present code vs the Python port of NASA EngineSim

Run from this folder:  python make_report_figures.py
Figures are written to ../figures/.
"""
import os

import numpy as np
import matplotlib.pyplot as plt

import turbojet_task2_maximum_locus as tj   # also applies the shared plot style
from enginesim_port import enginesim
import compare_enginesim as cmp

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
CRUISE = (0.85, 10000.0)                    # (M0, altitude m)

# one input changed at a time: (ENGINE key, increment, label)
CASES = [("Tt4", 50, r"$T_{t4}$ +50 K"), ("pi_c", 0.5, r"$\pi_c$ +0.5"),
         ("eta_c", 0.02, r"$\eta_c$ +0.02"), ("eta_t", 0.02, r"$\eta_t$ +0.02"),
         ("eta_b", 0.01, r"$\eta_b$ +0.01"), ("eta_n", 0.02, r"$\eta_n$ +0.02"),
         ("pi_d_max", 0.02, r"$\pi_{d,max}$ +0.02"), ("pi_b", 0.02, r"$\pi_b$ +0.02"),
         ("eta_m", 0.005, r"$\eta_m$ +0.005")]


def fig_sensitivity():
    base = tj.real_turbojet(*CRUISE)
    rows = []
    for key, d, lab in CASES:
        E = dict(tj.ENGINE)
        E[key] = E[key] + d
        r = tj.real_turbojet(*CRUISE, E)
        rows.append((lab, 100 * (r["Fs"] / base["Fs"] - 1), 100 * (r["TSFC"] / base["TSFC"] - 1)))

    bar, edge = "#3d5a80", "#273c56"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    labels = [r[0] for r in rows][::-1]
    y = np.arange(len(labels))
    for ax, j, title in [(axes[0], 1, r"Change in specific thrust $F_s$ [%]"),
                         (axes[1], 2, "Change in TSFC [%]")]:
        ax.set_axisbelow(True)
        for yy in y[::2]:
            ax.axhspan(yy - 0.5, yy + 0.5, color="#f5f5f3", lw=0, zorder=0)
        v = [r[j] for r in rows][::-1]
        ax.barh(y, v, height=0.5, color=bar, edgecolor=edge, linewidth=0.8, zorder=2)
        ax.axvline(0, color=tj.INK_2, lw=0.9, zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel(title)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=tj.GRID, lw=0.7)
        ax.set_ylim(-0.5, len(labels) - 0.5)
        for yy, vv in zip(y, v):
            ax.annotate(f"{vv:+.2f}", (vv, yy), xytext=(5 if vv >= 0 else -5, 0),
                        textcoords="offset points", ha="left" if vv >= 0 else "right",
                        va="center", fontsize=8, color=tj.INK_2)
        lo, hi = min(v + [0]), max(v + [0])
        pad = 0.22 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
    fig.suptitle(r"Sensitivity of the real cycle at cruise ($M_0$ = 0.85, 10 km)", color=tj.INK)
    fig.savefig(os.path.join(OUT, "fig4_sensitivity.png"), dpi=200, bbox_inches="tight")
    for lab, dfs, dtsfc in rows:
        print(f"  {lab:<24s} Fs {dfs:+6.2f} %   TSFC {dtsfc:+6.2f} %")


def fig_code_vs_enginesim():
    M = np.round(np.arange(0.0, 2.0001, 0.02), 2)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for hk in (0, 10):
        col = tj.ALT_COLORS[10] if hk else tj.ALT_COLORS[3]
        code = [tj.real_turbojet(m, hk * 1000.0) for m in M]
        esim = [enginesim(m, hk * 1000.0, cmp.engine_inputs_for(m), area_m2=0.13) for m in M]
        for ax, k, s in zip(axes, ["Fs", "TSFC", "eta_th"], [1, 1e6, 1]):
            yc = np.array([r[k] * s if r else np.nan for r in code])
            ye = np.array([r[k] * s if r else np.nan for r in esim])
            ok = np.isfinite(yc) & np.isfinite(ye)
            ax.fill_between(M, yc, ye, where=ok, color=col, alpha=0.10, lw=0)
            ax.plot(M, yc, color=col, lw=2.0, label=f"Present code, {hk} km")
            ax.plot(M, ye, color=col, lw=1.6, ls=(0, (5, 2.5)), label=f"EngineSim, {hk} km")
    for ax, lab in zip(axes, [r"Specific thrust $F_s$ [N s/kg]", "TSFC [g/(kN s)]",
                              r"Thermal efficiency $\eta_{th}$"]):
        ax.set_xlabel("Flight Mach number $M_0$")
        ax.set_ylabel(lab)
        ax.set_title(lab.split(" [")[0])
        ax.set_xlim(0, 2)
    axes[0].legend(loc="lower left")
    fig.suptitle("Present code (solid) vs NASA EngineSimU 1.8a (dashed), identical inputs; "
                 "shading = difference", color=tj.INK)
    fig.savefig(os.path.join(OUT, "fig5_code_vs_enginesim.png"), dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    print("Sensitivity at cruise:")
    fig_sensitivity()
    fig_code_vs_enginesim()
    print(f"Figures written to {os.path.normpath(OUT)}")
