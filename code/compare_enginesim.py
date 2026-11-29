"""
compare_enginesim.py - sweep M0 and altitude through BOTH your cycle code (turbojet_task2_maximum_locus.py)
and the Python port of NASA EngineSim (enginesim_port.py), with the same engine inputs,
then show comparison plots and write all numbers to a CSV file.

Put this file in the same folder as turbojet_task2_maximum_locus.py and enginesim_port.py, then run:
    python compare_enginesim.py
"""
import csv
import numpy as np
import matplotlib.pyplot as plt

import turbojet_task2_maximum_locus as tj
from enginesim_port import enginesim, OUR_J85_5

MACH = np.round(np.arange(0.0, tj.MACH_MAX + 1e-9, 0.05), 2)   # same Mach range as the group code
ALTS_KM = list(tj.ALTS)                            # same altitudes as the group code
CSV_FILE = "code_vs_enginesim.csv"


def engine_inputs_for(M0):
    """EngineSim inputs matching tj.ENGINE. When you type an inlet recovery into EngineSim it is
    used as-is at every Mach number, so we type the same value your code uses at this Mach."""
    E = dict(OUR_J85_5)
    E.update(T4_K=tj.ENGINE["Tt4"], cpr=tj.ENGINE["pi_c"], eta_c=tj.ENGINE["eta_c"],
             eta_b=tj.ENGINE["eta_b"], eta_t=tj.ENGINE["eta_t"], eta_n=tj.ENGINE["eta_n"],
             pi_b=tj.ENGINE["pi_b"], fhv_kJkg=tj.ENGINE["Q_R"] / 1e3)
    eta_r = 1.0 if M0 <= 1 else 1 - 0.075 * (M0 - 1) ** 1.35
    E["inlet"] = tj.ENGINE["pi_d_max"] * eta_r
    return E


def run_sweep():
    rows = []
    for hk in ALTS_KM:
        for M0 in MACH:
            c = tj.real_turbojet(M0, hk * 1000.0)
            e = enginesim(M0, hk * 1000.0, engine_inputs_for(M0), area_m2=0.13)
            if c:   # nozzle quantities in the same form EngineSim reports them
                c = dict(c, P9_kPa=c["P9"] / 1e3, EPR=c["Pt5"] / c["Pt2"])
            if e:
                e = dict(e, T9=e["T9_K"])
            row = dict(M0=M0, alt_km=hk)
            for k in ["Fs", "TSFC", "f", "eta_th", "eta_p", "eta_o", "Tt3", "Tt5",
                      "u9", "NPR", "P9_kPa", "T9", "EPR"]:
                row["code_" + k] = c[k] if c else np.nan
                row["esim_" + k] = e[k] if e else np.nan
            rows.append(row)
    with open(CSV_FILE, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {CSV_FILE}")
    return rows


def plot(rows):
    panels = [("Fs", 1, "Specific thrust $F_s$ [N s/kg]"), ("TSFC", 1e6, "TSFC [g/(kN s)]"),
              ("eta_th", 1, "Thermal efficiency"), ("eta_p", 1, "Propulsive efficiency"),
              ("eta_o", 1, "Overall efficiency")]
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(ALTS_KM)))
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    for ax, (k, s, lab) in zip(axes.flat, panels):
        for hk, col in zip(ALTS_KM, cols):
            rr = [r for r in rows if r["alt_km"] == hk]
            m = [r["M0"] for r in rr]
            ax.plot(m, [r["code_" + k] * s for r in rr], color=col, lw=2, label=f"{hk} km")
            ax.plot(m, [r["esim_" + k] * s for r in rr], color=col, lw=0, marker="o", ms=3.5)
        ax.set_xlabel("Flight Mach number $M_0$")
        ax.set_ylabel(lab)
        ax.set_title(lab.split(" [")[0])
        ax.grid(alpha=0.3)
    axes[0, 0].legend(title="lines = your code\ndots = EngineSim", fontsize=8)
    ax = axes.flat[5]
    for k, lab in [("Fs", "specific thrust"), ("TSFC", "TSFC"), ("eta_th", "thermal eff.")]:
        for hk, ls in [(0, "-"), (11, "--")]:
            rr = [r for r in rows if r["alt_km"] == hk]
            d = [100 * (r["esim_" + k] - r["code_" + k]) / r["code_" + k] for r in rr]
            ax.plot([r["M0"] for r in rr], d, ls=ls, label=f"{lab}, {hk} km")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title("Difference: (EngineSim - code) / code")
    ax.set_xlabel("Flight Mach number $M_0$")
    ax.set_ylabel("Difference [%]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.suptitle("Your cycle code vs NASA EngineSim (same engine inputs)", fontsize=14,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


XLSX_FILE = "code_vs_enginesim.xlsx"

# (key, column label, scale, number format)
XL_COLS = [("Fs", "Specific thrust Fs [N s/kg]", 1, "0.0"),
           ("TSFC", "TSFC [g/(kN s)]", 1e6, "0.00"),
           ("f", "Fuel-air ratio f", 1, "0.00000"),
           ("eta_th", "Thermal efficiency", 1, "0.0000"),
           ("eta_p", "Propulsive efficiency", 1, "0.0000"),
           ("eta_o", "Overall efficiency", 1, "0.0000"),
           ("Tt3", "Tt3 [K]", 1, "0.0"),
           ("Tt5", "Tt5 [K]", 1, "0.0"),
           ("u9", "Exit velocity u9 [m/s]", 1, "0.0"),
           ("NPR", "Nozzle pressure ratio Pt5/P0", 1, "0.000"),
           ("P9_kPa", "Nozzle exit pressure P9 [kPa]", 1, "0.00"),
           ("T9", "Nozzle exit temperature T9 [K]", 1, "0.0"),
           ("EPR", "Engine pressure ratio Pt5/Pt2", 1, "0.000")]


def write_excel(rows, path=XLSX_FILE):
    """Excel workbook: an Inputs sheet, an 'All data' sheet, and one sheet per altitude with
    code / EngineSim / % difference side by side for every output."""
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter
    except ImportError:
        print("openpyxl is not installed, so no Excel file was written. "
              "Install it with:  pip install openpyxl")
        return
    head_font = Font(bold=True, color="FFFFFF")
    fills = {"code": PatternFill("solid", fgColor="1F4E79"),
             "esim": PatternFill("solid", fgColor="C55A11"),
             "diff": PatternFill("solid", fgColor="595959"),
             "base": PatternFill("solid", fgColor="404040")}
    wrap = Alignment(wrap_text=True, horizontal="center", vertical="center")

    def header(ws, labels, kinds):
        ws.append(labels)
        for c, kind in enumerate(kinds, start=1):
            cell = ws.cell(row=1, column=c)
            cell.font, cell.fill, cell.alignment = head_font, fills[kind], wrap
        ws.row_dimensions[1].height = 45
        ws.freeze_panes = "C2"

    def num(x, s):
        return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x) * s

    wb = Workbook()

    # --- Inputs ---
    ws = wb.active
    ws.title = "Inputs"
    ws.append(["Engine inputs used by BOTH programs", "Value"])
    for c in (1, 2):
        ws.cell(row=1, column=c).font = Font(bold=True)
    for k in ["Tt4", "pi_c", "eta_c", "eta_t", "eta_b", "eta_m", "eta_n", "pi_b", "pi_d_max",
              "gamma_c", "cp_c", "gamma_t", "cp_t", "Q_R", "mdot_a_ref"]:
        ws.append([k, tj.ENGINE[k]])
    ws.append([])
    ws.append(["Notes"])
    ws.cell(row=ws.max_row, column=1).font = Font(bold=True)
    for note in ["'code' = turbojet_task2_maximum_locus.py; 'EngineSim' = Python port of NASA EngineSimU 1.8a "
                 "(Turbo.java, github.com/nasa/BGA), Design Mode, Gam(T) on, afterburner off.",
                 "eta_m, gamma and cp are used only by the cycle code; EngineSim has no mechanical "
                 "efficiency and computes gamma, cp from temperature.",
                 "Inlet recovery fed to EngineSim = pi_d_max x MIL-E-5007D factor at each Mach, "
                 "same as your code.",
                 "% difference = (EngineSim - code) / code x 100. Blank = infeasible point.",
                 "Nozzle columns: your code models a convergent nozzle (choked: exit Mach 1, "
                 "exit pressure above ambient). EngineSim computes V-exit as if fully expanded "
                 "to ambient pressure, so its exit velocity u9 is higher whenever Pt5/P0 is above ~1.85.",
                 "EngineSim's applet truncates displayed digits (0.01596 shows as 0.015)."]:
        ws.append([note])
    ws.column_dimensions["A"].width = 38
    ws.column_dimensions["B"].width = 12

    # --- All data (one row per point, long format for filtering / pivoting) ---
    ws = wb.create_sheet("All data")
    labels, kinds = ["M0", "Altitude [km]"], ["base", "base"]
    for _, lab, _, _ in XL_COLS:
        labels += [f"{lab}\ncode", f"{lab}\nEngineSim"]
        kinds += ["code", "esim"]
    header(ws, labels, kinds)
    for r in rows:
        line = [r["M0"], r["alt_km"]]
        for k, _, s, _ in XL_COLS:
            line += [num(r["code_" + k], s), num(r["esim_" + k], s)]
        ws.append(line)
    for i, (_, _, _, fmt) in enumerate(XL_COLS):
        for col in (3 + 2 * i, 4 + 2 * i):
            for row in range(2, ws.max_row + 1):
                ws.cell(row=row, column=col).number_format = fmt
    for c in range(1, len(labels) + 1):
        ws.column_dimensions[get_column_letter(c)].width = 13
    ws.auto_filter.ref = ws.dimensions

    # --- One sheet per altitude: code | EngineSim | % diff ---
    for hk in ALTS_KM:
        ws = wb.create_sheet(f"{hk} km")
        labels, kinds = ["M0", "Altitude [km]"], ["base", "base"]
        for _, lab, _, _ in XL_COLS:
            labels += [f"{lab}\ncode", f"{lab}\nEngineSim", f"{lab}\n% diff"]
            kinds += ["code", "esim", "diff"]
        header(ws, labels, kinds)
        for r in [r for r in rows if r["alt_km"] == hk]:
            line = [r["M0"], r["alt_km"]]
            for k, _, s, _ in XL_COLS:
                c, e = num(r["code_" + k], s), num(r["esim_" + k], s)
                d = 100 * (e - c) / c if (c not in (None, 0) and e is not None) else None
                line += [c, e, d]
            ws.append(line)
        for i, (_, _, _, fmt) in enumerate(XL_COLS):
            for row in range(2, ws.max_row + 1):
                ws.cell(row=row, column=3 + 3 * i).number_format = fmt
                ws.cell(row=row, column=4 + 3 * i).number_format = fmt
                ws.cell(row=row, column=5 + 3 * i).number_format = "0.0"
        for c in range(1, len(labels) + 1):
            ws.column_dimensions[get_column_letter(c)].width = 12

    wb.save(path)
    print(f"Wrote {path}")


if __name__ == "__main__":
    rows = run_sweep()
    write_excel(rows)
    fig = plot(rows)
    plt.show()
