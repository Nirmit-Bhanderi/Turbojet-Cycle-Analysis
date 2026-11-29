"""
AE 203 - Task 2: Turbojet cycle analysis vs flight Mach number and altitude
===========================================================================
Engine: GE J85-GE-5 (single-spool turbojet, convergent nozzle, afterburner off).

Engine data:
  - mdot_a = 20 kg/s (44 lb/s), pi_c = 7 (8 stages), Tt4 = 1640 F = 1166 K:
    Mattingly, Heiser & Pratt, Aircraft Engine Design, 2nd ed., AIAA 2002, Table C.1
  - Component efficiencies and pressure ratios: typical textbook values (assumed)

Run:  python turbojet_task2_maximum_locus.py
All figures and CSV files are saved in ./task2_results/ and the figures are also displayed.
Requires: numpy, matplotlib

Figures
  1A  Specific thrust and TSFC vs Mach number (all altitudes)
  1B  Thermal, propulsive and overall efficiency vs Mach, with maximum-efficiency loci
  1C  Optimum Mach number (maximum thermal / overall efficiency) vs altitude
  2A  Specific thrust, TSFC and net thrust vs altitude at fixed Mach numbers
  2B  Efficiencies vs altitude at fixed Mach numbers
  3A  Ideal vs real cycle: specific thrust and TSFC
  3B  Ideal vs real cycle: efficiencies
"""

import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# =====================================================================================
# 1. ENGINE DATA AND MODELLING ASSUMPTIONS
# =====================================================================================
ENGINE = dict(
    name="GE J85-GE-5 (turbojet)",
    mdot_a_ref=20.0,      # kg/s at sea-level static (44 lb/s, Mattingly Table C.1)
    pi_c=7.0,            # compressor pressure ratio (Mattingly Table C.1)
    Tt4=1166.0,          # K, turbine inlet temperature (1640 F, Mattingly Table C.1)
    eta_c=0.85,          # compressor isentropic efficiency (assumed)
    eta_t=0.88,          # turbine isentropic efficiency (assumed)
    eta_b=0.98,          # burner efficiency (assumed)
    eta_m=0.99,          # mechanical efficiency (assumed)
    eta_n=0.98,          # nozzle efficiency (assumed)
    pi_b=0.95,           # burner total-pressure ratio (assumed)
    pi_d_max=0.97,       # max inlet pressure recovery (assumed)
    gamma_c=1.40,
    cp_c=1005.0,         # J/(kg K)
    gamma_t=1.33,
    cp_t=1148.0,         # J/(kg K)
    Q_R=42.8e6,          # J/kg
)

OUTDIR = "task2_results"

# Sweep grids
MACH_MAX = 2.0                                   # all efficiency peaks lie below this; at sea
                                                 # level thrust -> 0 near M0 = 2.2, where TSFC and
                                                 # eta_p blow up, so the sweep stops at 2.0
MACH = np.linspace(0.0, MACH_MAX, 81)            # step 0.025
ALTS = [0, 3, 6, 8, 10, 11, 12]                  # km (troposphere + stratosphere)
HK_GRID = np.linspace(0, 16, 81)                 # km
MACH_LIST = [0.4, 0.8, 1.2, 1.6, 2.0]
DESIGN_POINTS = [(0.0, 0.0), (0.85, 10000.0)]    # (M0, altitude m)

METRIC_KEYS = ["Fs", "TSFC", "eta_th", "eta_p", "eta_o"]
METRIC_SCALE = [1, 1e6, 1, 1, 1]
METRIC_LABELS = ["Specific thrust $F_s$ [N s/kg]", "TSFC [g/(kN s)]",
                 r"Thermal efficiency $\eta_{th}$", r"Propulsive efficiency $\eta_p$",
                 r"Overall efficiency $\eta_o$"]

# =====================================================================================
# PLOT STYLE
#   Altitude and Mach are ordered magnitudes -> one-hue light-to-dark ramps
#   (blue for altitude, orange for Mach). Ideal vs real are two categories -> blue/orange.
# =====================================================================================
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"
ALT_RAMP = LinearSegmentedColormap.from_list(
    "alt", ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"])
MACH_RAMP = LinearSegmentedColormap.from_list(
    "mach", ["#f6a77f", "#eb6834", "#c8501f", "#9a3a14", "#6b260b"])

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": "#9a9993", "axes.linewidth": 0.8,
    "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlesize": 11,
    "axes.labelsize": 10, "font.size": 9.5,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2.0, "legend.frameon": False, "legend.fontsize": 9,
    "figure.titlesize": 13, "figure.titleweight": "bold",
})


def ramp_colors(cmap, n):
    return [cmap(x) for x in np.linspace(0.0, 1.0, n)]


ALT_COLORS = dict(zip(ALTS, ramp_colors(ALT_RAMP, len(ALTS))))
MACH_COLORS = dict(zip(MACH_LIST, ramp_colors(MACH_RAMP, len(MACH_LIST))))


# =====================================================================================
# 2. ATMOSPHERE AND CYCLE MODELS
# =====================================================================================
def isa(h):
    """ISA ambient static temperature T0 [K] and pressure P0 [Pa], valid from 0 to 20 km."""
    g, R = 9.80665, 287.05
    T_SL, P_SL = 288.15, 101325.0
    if h <= 11000.0:
        T0 = T_SL - 0.0065 * h
        P0 = P_SL * (T0 / T_SL) ** (g / (R * 0.0065))
    else:
        T11 = 216.65
        P11 = P_SL * (T11 / T_SL) ** (g / (R * 0.0065))
        T0 = T11
        P0 = P11 * np.exp(-g * (h - 11000.0) / (R * T11))
    return T0, P0


def real_turbojet(M0, h, E=ENGINE):
    """Real single-spool turbojet cycle (Mattingly / course notation).
    Stations: 0 freestream, 2 compressor face, 3 compressor exit,
    4 turbine inlet, 5 turbine exit, 9 nozzle exit.
    Tt, Pt = stagnation; T0, P0 = ambient static; U = flight speed; u9 = exit velocity.
    Returns a dict (per kg/s of inlet air), or None if the point is infeasible
    (Tt3 >= Tt4) or produces no positive thrust."""
    gc, cpc = E["gamma_c"], E["cp_c"]
    gt, cpt = E["gamma_t"], E["cp_t"]
    Rc = cpc * (gc - 1) / gc
    Rt = cpt * (gt - 1) / gt

    T0, P0 = isa(h)
    U = M0 * np.sqrt(gc * Rc * T0)

    # Inlet/diffuser (0 -> 2), MIL-E-5007D recovery above Mach 1
    tau_r = 1 + 0.5 * (gc - 1) * M0**2
    eta_r = 1.0 if M0 <= 1 else 1 - 0.075 * (M0 - 1) ** 1.35
    pi_d = E["pi_d_max"] * eta_r
    Tt2 = T0 * tau_r
    Pt2 = P0 * tau_r ** (gc / (gc - 1)) * pi_d

    # Compressor (2 -> 3)
    tau_c = 1 + (E["pi_c"] ** ((gc - 1) / gc) - 1) / E["eta_c"]
    Tt3 = Tt2 * tau_c
    Pt3 = Pt2 * E["pi_c"]
    w_c = cpc * (Tt3 - Tt2)

    # Burner (3 -> 4): f = (tau_lam - tau_r tau_c) / (eta_b Q_R / (cpc T0) - tau_lam)
    Tt4 = E["Tt4"]
    Pt4 = Pt3 * E["pi_b"]
    if Tt4 <= Tt3:
        return None
    tau_lam = cpt * Tt4 / (cpc * T0)
    f = (tau_lam - tau_r * tau_c) / (E["eta_b"] * E["Q_R"] / (cpc * T0) - tau_lam)

    # Turbine (4 -> 5): eta_m (1 + f) cpt (Tt4 - Tt5) = cpc (Tt3 - Tt2)
    #   tau_t = 1 - tau_r (tau_c - 1) / (eta_m (1 + f) tau_lam)
    tau_t = 1 - tau_r * (tau_c - 1) / (E["eta_m"] * (1 + f) * tau_lam)
    Tt5 = Tt4 * tau_t
    Tt5s = Tt4 - (Tt4 - Tt5) / E["eta_t"]
    if Tt5s <= 0:
        return None
    Pt5 = Pt4 * (Tt5s / Tt4) ** (gt / (gt - 1))

    # Nozzle (5 -> 9), convergent
    p_crit_ratio = ((gt + 1) / 2) ** (gt / (gt - 1))
    NPR = Pt5 / P0
    if NPR > p_crit_ratio:
        # Choked: exit Mach 1, exit pressure above ambient -> pressure thrust
        T9_ideal = Tt5 * 2 / (gt + 1)
        P9 = Pt5 / p_crit_ratio
        u9_ideal = np.sqrt(gt * Rt * T9_ideal)
        A9_per_mdot_a = (1 + f) / (P9 / (Rt * T9_ideal) * u9_ideal)
        F_press = (P9 - P0) * A9_per_mdot_a
        u9 = u9_ideal * np.sqrt(E["eta_n"])
        T9 = Tt5 - u9**2 / (2 * cpt)          # energy balance with the nozzle loss
        choked = True
    else:
        # Unchoked: fully expanded to ambient
        P9 = P0
        T9s = Tt5 * (P0 / Pt5) ** ((gt - 1) / gt)
        T9 = Tt5 - E["eta_n"] * (Tt5 - T9s)
        u9 = np.sqrt(2 * cpt * E["eta_n"] * (Tt5 - T9s))
        F_press = 0.0
        choked = False

    # Performance
    Fs = (1 + f) * u9 - U + F_press
    if Fs <= 0:
        return None
    TSFC = f / Fs
    u_eff = (Fs + U) / (1 + f)           # equivalent fully-expanded exit velocity
    dKE = 0.5 * ((1 + f) * u_eff**2 - U**2)
    eta_th = dKE / (f * E["Q_R"])
    eta_p = Fs * U / dKE
    eta_o = eta_th * eta_p

    return dict(M0=M0, h=h, U=U, Tt2=Tt2, Pt2=Pt2, Tt3=Tt3, Pt3=Pt3, Tt4=Tt4, Pt4=Pt4,
                Tt5=Tt5, Pt5=Pt5, f=f, u9=u9, P9=P9, T9=T9, NPR=NPR, choked=choked,
                Fs=Fs, TSFC=TSFC, eta_th=eta_th, eta_p=eta_p, eta_o=eta_o,
                P0=P0, T0=T0, pi_d=pi_d)


def ideal_turbojet(M0, h, E=ENGINE):
    """Ideal air-standard turbojet cycle (no losses, cold-air properties, fully expanded)."""
    g, cp = E["gamma_c"], E["cp_c"]
    R = cp * (g - 1) / g
    T0, _ = isa(h)
    U = M0 * np.sqrt(g * R * T0)
    tau_r = 1 + 0.5 * (g - 1) * M0**2
    tau_c = E["pi_c"] ** ((g - 1) / g)
    tau_lam = E["Tt4"] / T0
    tau_t = 1 - tau_r * (tau_c - 1) / tau_lam
    if tau_t <= 0 or tau_lam <= tau_r * tau_c:
        return None
    u9 = np.sqrt(2 * cp * T0 * tau_lam * tau_t * (1 - 1 / (tau_r * tau_c * tau_t)))
    f = cp * T0 * (tau_lam - tau_r * tau_c) / E["Q_R"]
    Fs = u9 - U
    if Fs <= 0:
        return None
    eta_th = 1 - 1 / (tau_r * tau_c)
    eta_p = 2 / (1 + u9 / U) if U > 0 else 0.0
    return dict(M0=M0, h=h, Fs=Fs, TSFC=f / Fs, f=f, eta_th=eta_th,
                eta_p=eta_p, eta_o=eta_th * eta_p, u9=u9, U=U)


def engine_airflow(r, E=ENGINE):
    """Air mass flow [kg/s] at this flight condition, assuming the engine runs at its
    sea-level-static corrected airflow: mdot ~ Pt2 / sqrt(Tt2)."""
    T_ref = 288.15
    P_ref = 101325.0 * E["pi_d_max"]
    return E["mdot_a_ref"] * (r["Pt2"] / P_ref) * np.sqrt(T_ref / r["Tt2"])


# =====================================================================================
# 3. HELPERS
# =====================================================================================
def get_metric_array(results, key, scale=1.0):
    """Extract a metric from a list of result dicts (NaN where infeasible)."""
    return np.array([r[key] * scale if r is not None else np.nan for r in results])


def find_peak(h_km, key, mach_max=MACH_MAX, n=4401):
    """Mach number and value of the maximum of `key` at altitude h_km, on a fine grid.
    Returns (mach, value, at_edge) - at_edge is True if the maximum sits on the grid end."""
    m = np.linspace(0.0, mach_max, n)
    y = get_metric_array([real_turbojet(x, h_km * 1000.0) for x in m], key)
    if not np.isfinite(y).any():
        return np.nan, np.nan, False
    i = int(np.nanargmax(y))
    last_valid = np.flatnonzero(np.isfinite(y))[-1]
    return m[i], y[i], i == last_valid


def design_point_table(M0, h, E=ENGINE):
    """Print real and ideal cycle comparison at one flight condition."""
    r, i = real_turbojet(M0, h, E), ideal_turbojet(M0, h, E)
    print(f"\n=== {E['name']} | M0 = {M0:.2f}, h = {h/1000:.1f} km ===")
    if r is None or i is None:
        print("This operating point is infeasible (Tt3 >= Tt4 or no positive thrust).")
        return
    print(f"Station data (real): Tt2={r['Tt2']:.0f} K  Tt3={r['Tt3']:.0f} K  "
          f"Tt4={r['Tt4']:.0f} K  Tt5={r['Tt5']:.0f} K  Pt3/P0={r['Pt3']/r['P0']:.2f}  "
          f"Pt5/P0={r['Pt5']/r['P0']:.2f}  nozzle {'choked' if r['choked'] else 'unchoked'}")
    print(f"{'Quantity':<28s}{'Ideal':>14s}{'Real':>14s}")
    for lab, k in zip(["Specific thrust [N s/kg]", "TSFC [g/(kN s)]", "Fuel-air ratio f",
                       "Thermal efficiency", "Propulsive efficiency", "Overall efficiency"],
                      ["Fs", "TSFC", "f", "eta_th", "eta_p", "eta_o"]):
        s = 1e6 if k == "TSFC" else 1
        print(f"{lab:<28s}{i[k]*s:14.4f}{r[k]*s:14.4f}")
    mdot = engine_airflow(r, E)
    F = r["Fs"] * mdot
    print(f"Airflow {mdot:.2f} kg/s (constant corrected flow, {E['mdot_a_ref']:.0f} kg/s at SLS)"
          f"  ->  net thrust {F/1e3:.2f} kN ({F/4.4482:.0f} lbf)")


def label_line_end(ax, x, y, text, color):
    """Direct label at the last finite point of a line."""
    ok = np.flatnonzero(np.isfinite(y))
    if ok.size:
        ax.annotate(text, (x[ok[-1]], y[ok[-1]]), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK_2)


def finish(fig, title, fname, window_title):
    fig.suptitle(title, color=INK)
    try:
        fig.canvas.manager.set_window_title(window_title)
    except Exception:
        pass
    fig.savefig(os.path.join(OUTDIR, fname), dpi=200, bbox_inches="tight")


# =====================================================================================
# 4. FIGURES
# =====================================================================================
def fig_vs_mach_thrust(S):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)
    for ax, ik in zip(axes, [0, 1]):
        for hk, res in zip(ALTS, S):
            y = get_metric_array(res, METRIC_KEYS[ik], METRIC_SCALE[ik])
            ls = (0, (5, 3)) if hk > 11 else "-"   # 12 km lies on top of 11 km
            ax.plot(MACH, y, color=ALT_COLORS[hk], ls=ls, label=f"{hk:g} km")
        ax.set_xlabel("Flight Mach number $M_0$")
        ax.set_ylabel(METRIC_LABELS[ik])
        ax.set_title(METRIC_LABELS[ik].split(" [")[0])
        ax.set_xlim(0, MACH_MAX)
    axes[0].legend(title="Altitude", ncol=2, loc="upper right")
    axes[1].text(0.02, 0.97, "Above 11 km the static temperature is constant,\n"
                 "so the 11 km and 12 km curves coincide.",
                 transform=axes[1].transAxes, va="top", fontsize=8.5, color=INK_2)
    finish(fig, f"{ENGINE['name']} - specific thrust and TSFC vs Mach number",
           "fig1a_thrust_TSFC_vs_mach.png", "Fig 1A - thrust and TSFC vs Mach")
    return fig


def fig_vs_mach_eff(S, peaks):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), constrained_layout=True)
    for ax, ik in zip(axes, [2, 3, 4]):
        key = METRIC_KEYS[ik]
        for hk, res in zip(ALTS, S):
            y = get_metric_array(res, key)
            ls = (0, (5, 3)) if hk > 11 else "-"
            ax.plot(MACH, y, color=ALT_COLORS[hk], ls=ls, label=f"{hk:g} km")
        if key in peaks:
            pm = np.array([peaks[key][hk][0] for hk in ALTS])
            pv = np.array([peaks[key][hk][1] for hk in ALTS])
            ax.plot(pm, pv, ls=(0, (1, 1.4)), color=INK, lw=1.4, marker="o", ms=5,
                    mfc=INK, mec="white", mew=0.9, zorder=5, label="Maximum-efficiency locus")
        ax.set_xlabel("Flight Mach number $M_0$")
        ax.set_ylabel(METRIC_LABELS[ik])
        ax.set_title(METRIC_LABELS[ik])
        ax.set_xlim(0, MACH_MAX)
    axes[0].legend(title="Altitude", ncol=2, loc="lower center")
    finish(fig, f"{ENGINE['name']} - efficiencies vs Mach number (markers = maxima)",
           "fig1b_efficiencies_vs_mach.png", "Fig 1B - efficiencies vs Mach")
    return fig


def fig_optimum_mach(peaks):
    fig, ax = plt.subplots(figsize=(7.5, 5.2), constrained_layout=True)
    h = np.array(ALTS, float)
    for key, col, lab in [("eta_th", BLUE, "Maximum thermal efficiency"),
                          ("eta_o", ORANGE, "Maximum overall efficiency")]:
        m = [peaks[key][hk][0] for hk in ALTS]
        ax.plot(m, h, "-", color=col, lw=1.8, marker="o", ms=6, mfc=col, mec="white",
                mew=1.0, label=lab)
        for hk, mm in zip(ALTS, m):
            ax.annotate(f"{peaks[key][hk][1]:.3f}", (mm, hk), xytext=(7, -3),
                        textcoords="offset points", fontsize=8, color=INK_2)
    ax.axhline(11, color="#9a9993", lw=1, ls="--")
    ax.text(ax.get_xlim()[0] + 0.01, 11.15, "tropopause", fontsize=8, color=INK_2)
    ax.set_xlabel("Flight Mach number at the maximum")
    ax.set_ylabel("Altitude [km]")
    ax.set_title("Optimum Mach number vs altitude (labels = maximum value)")
    ax.legend(loc="lower right")
    finish(fig, f"{ENGINE['name']} - Mach number of maximum efficiency",
           "fig1c_optimum_mach_vs_altitude.png", "Fig 1C - optimum Mach")
    return fig


def fig_vs_altitude(A):
    figs = []
    # 2A: specific thrust, TSFC and net thrust
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), constrained_layout=True)
    for m, res in zip(MACH_LIST, A):
        col = MACH_COLORS[m]
        axes[0].plot(HK_GRID, get_metric_array(res, "Fs"), color=col, label=f"$M_0$ = {m:.1f}")
        axes[1].plot(HK_GRID, get_metric_array(res, "TSFC", 1e6), color=col)
        thrust = np.array([r["Fs"] * engine_airflow(r) / 1e3 if r else np.nan for r in res])
        axes[2].plot(HK_GRID, thrust, color=col)
    for ax, lab in zip(axes, [METRIC_LABELS[0], METRIC_LABELS[1],
                              "Net thrust [kN] (constant corrected airflow)"]):
        ax.axvline(11, color="#9a9993", lw=1, ls="--")
        ax.set_xlabel("Altitude [km]")
        ax.set_ylabel(lab)
        ax.set_title(lab.split(" [")[0])
        ax.set_xlim(0, HK_GRID[-1])
    axes[0].legend(title="Flight Mach", loc="best")
    axes[2].text(11.2, axes[2].get_ylim()[1] * 0.95, "tropopause", fontsize=8, color=INK_2,
                 va="top")
    finish(fig, f"{ENGINE['name']} - thrust and TSFC vs altitude",
           "fig2a_thrust_TSFC_vs_altitude.png", "Fig 2A - thrust vs altitude")
    figs.append(fig)

    # 2B: efficiencies
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), constrained_layout=True)
    for ax, ik in zip(axes, [2, 3, 4]):
        for m, res in zip(MACH_LIST, A):
            ax.plot(HK_GRID, get_metric_array(res, METRIC_KEYS[ik]), color=MACH_COLORS[m],
                    label=f"$M_0$ = {m:.1f}")
        ax.axvline(11, color="#9a9993", lw=1, ls="--")
        ax.set_xlabel("Altitude [km]")
        ax.set_ylabel(METRIC_LABELS[ik])
        ax.set_title(METRIC_LABELS[ik])
        ax.set_xlim(0, HK_GRID[-1])
    axes[0].legend(title="Flight Mach", loc="best")
    finish(fig, f"{ENGINE['name']} - efficiencies vs altitude (dashed line = tropopause)",
           "fig2b_efficiencies_vs_altitude.png", "Fig 2B - efficiencies vs altitude")
    figs.append(fig)
    return figs


def fig_ideal_vs_real():
    figs = []
    data = {hk: ([real_turbojet(m, hk * 1000.0) for m in MACH],
                 [ideal_turbojet(m, hk * 1000.0) for m in MACH]) for hk in [0, 10]}
    for idx, size, title, fname, win in [
            ([0, 1], (13, 5.2), "specific thrust and TSFC", "fig3a_ideal_vs_real_thrust_TSFC.png",
             "Fig 3A - ideal vs real"),
            ([2, 3, 4], (16, 5.2), "efficiencies", "fig3b_ideal_vs_real_efficiencies.png",
             "Fig 3B - ideal vs real")]:
        fig, axes = plt.subplots(1, len(idx), figsize=size, constrained_layout=True)
        for ax, ik in zip(axes, idx):
            for hk, ls in [(0, "-"), (10, (0, (5, 3)))]:
                real, ideal = data[hk]
                yi = get_metric_array(ideal, METRIC_KEYS[ik], METRIC_SCALE[ik])
                yr = get_metric_array(real, METRIC_KEYS[ik], METRIC_SCALE[ik])
                ax.plot(MACH, yi, color=BLUE, ls=ls, label=f"Ideal, {hk} km")
                ax.plot(MACH, yr, color=ORANGE, ls=ls, label=f"Real, {hk} km")
                ok = np.isfinite(yi) & np.isfinite(yr)
                ax.fill_between(MACH, yi, yr, where=ok, color="#9a9993", alpha=0.12, lw=0)
            ax.set_xlabel("Flight Mach number $M_0$")
            ax.set_ylabel(METRIC_LABELS[ik])
            ax.set_title(METRIC_LABELS[ik].split(" [")[0])
            ax.set_xlim(0, MACH_MAX)
        axes[0].legend(loc="best")
        finish(fig, f"Ideal vs real cycle - {title} (grey band = loss from irreversibilities)",
               fname, win)
        figs.append(fig)
    return figs


# =====================================================================================
# 5. MAIN
# =====================================================================================
def main():
    os.makedirs(OUTDIR, exist_ok=True)

    for m0, h0 in DESIGN_POINTS:
        design_point_table(m0, h0)

    print("\nComputing sweeps ...")
    S = [[real_turbojet(m, hk * 1000.0) for m in MACH] for hk in ALTS]          # Mach sweeps
    A = [[real_turbojet(m, hk * 1000.0) for hk in HK_GRID] for m in MACH_LIST]  # altitude sweeps

    # Full Mach-altitude sweep to CSV
    with open(os.path.join(OUTDIR, "task2_sweep_mach_altitude.csv"), "w", newline="") as fh:
        fh.write("alt_km,M0,Fs_Ns_per_kg,TSFC_g_per_kNs,eta_th,eta_p,eta_o,f,"
                 "airflow_kg_s,net_thrust_kN\n")
        for hk, res in zip(ALTS, S):
            for m, r in zip(MACH, res):
                if r is not None:
                    mdot = engine_airflow(r)
                    fh.write(f"{hk:g},{m:.3f},{r['Fs']:.2f},{r['TSFC']*1e6:.3f},"
                             f"{r['eta_th']:.4f},{r['eta_p']:.4f},{r['eta_o']:.4f},{r['f']:.5f},"
                             f"{mdot:.3f},{r['Fs']*mdot/1e3:.3f}\n")

    # Maximum-efficiency locus (fine Mach grid, independent of the plotting grid)
    peaks = {key: {hk: find_peak(hk, key) for hk in ALTS} for key in ["eta_th", "eta_o"]}
    print("\n========== MAXIMUM EFFICIENCY LOCUS ==========")
    for key, lab in [("eta_th", "Thermal efficiency"), ("eta_o", "Overall efficiency")]:
        print(f"\n{lab}")
        print(f"{'Altitude(km)':>12s} {'Mach at Max':>12s} {'Maximum':>10s}")
        for hk in ALTS:
            m, v, edge = peaks[key][hk]
            note = "   <- at end of Mach range, increase MACH_MAX" if edge else ""
            print(f"{hk:12.1f} {m:12.3f} {v:10.4f}{note}")
    with open(os.path.join(OUTDIR, "maximum_efficiency_locus.csv"), "w", newline="") as fh:
        fh.write("altitude_km,thermal_efficiency_max_mach,thermal_efficiency_max,"
                 "overall_efficiency_max_mach,overall_efficiency_max\n")
        for hk in ALTS:
            (m1, v1, _), (m2, v2, _) = peaks["eta_th"][hk], peaks["eta_o"][hk]
            fh.write(f"{hk:.2f},{m1:.4f},{v1:.6f},{m2:.4f},{v2:.6f}\n")

    print("\nBuilding figures ...")
    figs = [fig_vs_mach_thrust(S), fig_vs_mach_eff(S, peaks), fig_optimum_mach(peaks)]
    figs += fig_vs_altitude(A)
    figs += fig_ideal_vs_real()

    # Selected sweep results
    print("\nSelected sweep results (real cycle)")
    print(f"{'h[km]':>6s}{'M0':>6s}{'F_s[Ns/kg]':>12s}{'TSFC[g/kNs]':>13s}"
          f"{'eta_th':>9s}{'eta_p':>9s}{'eta_o':>9s}{'F[kN]':>8s}")
    for hk in [0, 5, 10, 11]:
        for m in [0.0, 0.5, 0.8, 1.2, 1.6, 2.0]:
            r = real_turbojet(m, hk * 1000.0)
            if r is not None:
                print(f"{hk:6d}{m:6.1f}{r['Fs']:12.1f}{r['TSFC']*1e6:13.2f}"
                      f"{r['eta_th']:9.3f}{r['eta_p']:9.3f}{r['eta_o']:9.3f}"
                      f"{r['Fs']*engine_airflow(r)/1e3:8.2f}")

    print(f"\nFigures and CSV files saved in ./{OUTDIR}/  -  close the windows to exit.")
    plt.show()
    return figs


if __name__ == "__main__":
    main()
