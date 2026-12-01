# Turbojet Cycle Analysis: GE J85-GE-5

AE 203 course assignment, Task 2 (Group 1). Cycle analysis of a single-spool turbojet as a function of flight Mach number $M_0$ and altitude $h$, applied to the General Electric J85-GE-5 (afterburner off), and compared with NASA EngineSim and published engine data.

The code computes the real and ideal cycles station by station (Mattingly notation, as used in the course) and gives specific thrust $F_s$, TSFC, and thermal, propulsive and overall efficiencies over $0 \le M_0 \le 2$ and altitudes from 0 to 16 km.

## Repository structure

```
code/
  turbojet_task2_maximum_locus.py   real and ideal cycle, Mach/altitude sweeps,
                                    maximum-efficiency locus, figures 1a-3b, CSV output
  enginesim_port.py                 Python re-implementation of NASA EngineSimU 1.8a
                                    (turbojet, Design Mode), translated from NASA's Java source
  compare_enginesim.py              present code vs EngineSim over the Mach-altitude grid,
                                    CSV and Excel output
  make_report_figures.py            sensitivity figure (fig4) and code-vs-EngineSim figure (fig5)
figures/                            all figures used in the report
results/                            sweep data, maximum-efficiency locus, comparison tables, run log
main.tex                            LaTeX source of the report (uses figures/ and code/)
```

## Running the code

Requires Python 3 with NumPy and Matplotlib (and openpyxl for the Excel output):

```
pip install -r requirements.txt
cd code
python turbojet_task2_maximum_locus.py   # tables, figures 1a-3b and CSVs in code/task2_results/
python compare_enginesim.py              # code_vs_enginesim.csv / .xlsx and comparison plot
python make_report_figures.py            # figures/fig4_sensitivity.png, figures/fig5_code_vs_enginesim.png
python enginesim_port.py                 # check of the EngineSim port against the applet (J85 model, SLS)
```

The figures and data in `figures/` and `results/` were generated with these scripts.

## Engine data and inputs

| Parameter | Value | Source |
|---|---|---|
| Air mass flow (SLS) | 20 kg/s (44 lb/s) | Mattingly, *Aircraft Engine Design*, Table C.1 |
| Compressor pressure ratio $\pi_c$ | 7 (8 stages) | Mattingly, Table C.1 |
| Turbine inlet temperature $T_{t4}$ | 1166 K (1640 °F) | Mattingly, Table C.1 |
| $\eta_c$, $\eta_t$, $\eta_b$, $\eta_m$, $\eta_n$ | 0.85, 0.88, 0.98, 0.99, 0.98 | assumed (typical values) |
| $\pi_{d,\max}$, $\pi_b$ | 0.97, 0.95 | assumed |
| $\gamma_c$, $c_{pc}$ / $\gamma_t$, $c_{pt}$ | 1.40, 1005 J/(kg K) / 1.33, 1148 J/(kg K) | standard values |
| $Q_R$ | 42.8 MJ/kg | Jet A / JP-8 |

## Main results

| | Sea-level static | $M_0 = 0.85$, 10 km |
|---|---|---|
| Specific thrust $F_s$ [N s/kg] | 665.1 | 566.3 |
| TSFC [g/(kN s)] | 29.46 | 37.28 |
| Thermal / propulsive / overall efficiency | 0.259 / 0 / 0 | 0.329 / 0.485 / 0.160 |
| Net thrust [kN] | 13.30 | 5.03 |

- Maximum overall efficiency occurs at $M_0$ = 1.54 (sea level) to 1.92 (11 km); maximum thermal efficiency at $M_0$ = 1.19 to 1.43.
- The turbine inlet temperature is the most influential input (+50 K gives +5.2 % specific thrust); each assumed component efficiency changes the results by about 1 %.
- Against EngineSim (same inputs) the station temperatures agree within 1 % and the subsonic specific thrust within 2 %. TSFC and thermal efficiency differ because of the fuel-air ratio formula and EngineSim's fully expanded nozzle model.
- Against the published J85-GE-17 (same core, no afterburner): thrust within 5 % (13.30 vs 12.68 kN), TSFC 29.5 vs 28.0 g/(kN s).

## Notation

Stagnation quantities $T_t$, $P_t$; ambient static $T_0$, $P_0$; flight speed $U = M_0 a_0$; exit velocity $u_9$; $\tau_\lambda = c_{pt}T_{t4}/(c_{pc}T_0)$; stations 0 (free stream), 2 (compressor face), 3 (compressor exit), 4 (turbine inlet), 5 (turbine exit), 9 (nozzle exit).

## References

1. J. D. Mattingly, W. H. Heiser, D. T. Pratt, *Aircraft Engine Design*, 2nd ed., AIAA, 2002.
2. J. D. Mattingly, *Elements of Propulsion: Gas Turbines and Rockets*, AIAA, 2006.
3. NASA Glenn Research Center, [EngineSimU 1.8a](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/enginesimu/).
4. NASA, [Beginner's Guide to Aeronautics simulations source code](https://github.com/nasa/BGA).
