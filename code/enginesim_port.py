"""
enginesim_port.py - Python re-implementation of NASA EngineSimU 1.8a (turbojet, Design Mode,
afterburner off), translated line by line from NASA's published Java source (Turbo.java,
https://github.com/nasa/BGA, Applets/EngineSimU.zip): getFreeStream, getThermo, getGeo, getPerform.

Lets you sweep many (M0, altitude) points automatically instead of typing them into the applet.
Output keys use the course notation (Fs, U, u9, Tt3, Tt5, T9, P9; EngineSim calls the
nozzle exit station 8). Internally works in EngineSim's own English units (R, psi, lbm, lbf, ft/s) exactly like the Java,
and converts to SI only for output.

Validate first:  python enginesim_port.py   (prints the J85 model at sea-level static, which should
match the applet: Fnet 16404 N, airflow 24.046 kg/s, Fn/air 682.1, TSFC 0.091, f 0.017, eff 0.311,
V-exit 679 m/s, T8 805 K, Pexit 133.267 kPa, EPR 2.491, ETR 3.497, M2 0.386)
"""
import math

RGAS = 1718.0      # ft2/(s2 R)
G0 = 32.2          # ft/s2
LBF_S_PER_LBM_TO_N_S_PER_KG = 4.44822 / 0.453592   # 9.80665
SFC_TO_KG_PER_N_HR = 0.453592 / 4.44822             # lbm/(lbf hr) -> kg/(N hr)


def get_gama(t, opt):
    if opt == 0:
        return 1.4
    return -7.6942651e-13 * t**3 + 1.3764661e-08 * t**2 - 7.8185709e-05 * t + 1.436914


def get_cp(t, opt):
    if opt == 0:
        return 0.2399
    return -4.4702130e-13 * t**3 - 5.1286514e-10 * t**2 + 2.8323331e-05 * t + 0.2245283


def get_air(mach, gamma):
    fac2 = (gamma + 1.0) / (2.0 * (gamma - 1.0))
    fac1 = (1.0 + 0.5 * (gamma - 1.0) * mach * mach) ** fac2
    return 0.50161 * math.sqrt(gamma) * mach / fac1


def get_mach(sub, corair, gamma):
    chokair = get_air(1.0, gamma)
    if corair > chokair:
        return 1.0
    airo = 0.25618
    if sub == 1:
        macho = 1.0
    else:
        macho = 1.703 if sub == 2 else 0.5
        it = 1
        machn = macho - 0.2
        while abs(corair - airo) > 0.0001 and it < 20:
            airn = get_air(machn, gamma)
            deriv = (airn - airo) / (machn - macho)
            airo = airn
            macho = machn
            machn = macho + (corair - airo) / deriv
            it += 1
    return macho


# Inputs in SI (as typed into the applet in Metric units)
J85_MODEL = dict(            # EngineSim "Load J85 Model" (from loadJ85() in Turbo.java)
    T4_K=2260.0 / 1.8, cpr=8.3, eta_c=0.822, eta_b=0.982, eta_t=0.882, eta_n=0.978,
    pi_b=0.85, inlet=None,   # None = EngineSim default (MIL-spec: 1.0 subsonic)
    fhv_kJkg=18600.0 * 2.326, area_m2=1.753 * 0.092903, a8rat=0.467, arsched=1, gamopt=1,
)

OUR_J85_5 = dict(            # your ENGINE dictionary entered into EngineSim
    T4_K=1166.0, cpr=7.0, eta_c=0.85, eta_b=0.98, eta_t=0.88, eta_n=0.98,
    pi_b=0.95, inlet=0.97, fhv_kJkg=42800.0, area_m2=None, a8rat=0.467, arsched=1, gamopt=1,
)


def enginesim(M0, alt_m, E, area_m2=None):
    """One EngineSim Design-Mode turbojet point. Returns dict of SI outputs."""
    gama = 1.4
    gamopt = E["gamopt"]
    # ---------- getFreeStream (input Mach + altitude) ----------
    alt = alt_m / 0.3048
    if alt < 36152.0:
        ts0 = 518.6 - 3.56 * alt / 1000.0
        ps0 = 2116.0 * (ts0 / 518.6) ** 5.256
    elif alt <= 82345.0:
        ts0 = 389.98
        ps0 = 2116.0 * 0.2236 * math.exp((36000.0 - alt) / (53.35 * 389.98))
    else:
        ts0 = 389.98 + 1.645 * (alt - 82345) / 1000.0
        ps0 = 2116.0 * 0.02456 * (ts0 / 389.98) ** -11.388
    a0 = math.sqrt(gama * RGAS * ts0)
    u0 = M0 * a0
    tt0 = ts0 * (1.0 + 0.5 * (gama - 1.0) * M0 * M0)
    pt0 = ps0 * (tt0 / ts0) ** (gama / (gama - 1.0)) / 144.0
    ps0 = ps0 / 144.0
    cpair = get_cp(tt0, gamopt)

    # ---------- getThermo (design, turbojet) ----------
    if E["inlet"] is None:  # MIL-spec default
        prat2 = 1.0 - 0.075 * (M0 - 1.0) ** 1.35 if M0 > 1.0 else 1.0
    else:
        prat2 = E["inlet"]
    tt2 = tt0
    gam2, cp2 = get_gama(tt2, gamopt), get_cp(tt2, gamopt)
    pt2 = pt0 * prat2
    prat3 = E["cpr"]
    delhc = (cp2 * tt2 / E["eta_c"]) * (prat3 ** ((gam2 - 1.0) / gam2) - 1.0)
    tt3 = tt2 + delhc / cp2
    pt3 = pt2 * prat3
    trat3 = tt3 / tt2
    tt4 = E["T4_K"] * 1.8
    gam4, cp4 = get_gama(tt4, gamopt), get_cp(tt4, gamopt)
    trat4 = tt4 / tt3
    prat4 = E["pi_b"]
    pt4 = pt3 * prat4
    tt5 = tt4 - delhc / cp4
    trat5 = tt5 / tt4
    base = 1.0 - delhc / cp4 / tt4 / E["eta_t"]
    if base <= 0:
        return None
    prat5 = base ** (gam4 / (gam4 - 1.0))
    pt5 = pt4 * prat5
    epr = prat3 * prat4 * prat5
    etr = trat3 * trat4 * trat5
    if tt4 <= tt3:
        return None

    # ---------- getGeo ----------
    acore = (area_m2 if area_m2 is not None else (E["area_m2"] or 0.15)) / 0.092903  # ft2
    a8max = min(0.75 * math.sqrt(etr) / epr, 1.0)
    a8rat = E["a8rat"]
    if a8rat > a8max or E["arsched"] == 0:
        a8rat = a8max
    a8 = a8rat * acore

    # ---------- getPerform ----------
    cp3 = get_cp(tt3, gamopt)
    game = get_gama(tt5, gamopt)
    fac1 = (game - 1.0) / game
    eta7 = max(E["eta_n"], 0.8)
    eta4 = max(E["eta_b"], 0.8)
    pt8 = epr * prat2 * pt0
    eair = get_air(1.0, game) * 144.0 * a8 * pt8 / 14.7 / math.sqrt(etr * tt0 / 518.0)
    m2 = get_mach(0, eair * math.sqrt(tt0 / 518.0) / (prat2 * pt0 / 14.7 * acore * 144.0), gama)
    npr = pt8 / ps0
    if npr <= 1.0:
        return None
    uexit = math.sqrt(2.0 * RGAS / fac1 * etr * tt0 * eta7 * (1.0 - (1.0 / npr) ** fac1))
    pexit = ps0 if npr <= 1.893 else 0.52828 * pt8
    fgros = (uexit + (pexit - ps0) * 144.0 * a8 / eair) / G0
    dram = u0 / G0
    fnet = fgros - dram
    fhv = E["fhv_kJkg"] / 2.326          # BTU/lbm
    fa = (trat4 - 1.0) / (eta4 * fhv / (cp3 * tt3) - trat4)
    if fnet <= 0:
        return None
    sfc = 3600.0 * fa / fnet
    t8 = etr * tt0 - uexit * uexit / (2.0 * RGAS * game / (game - 1.0))
    eteng = ((1.0 + fa) * uexit**2 - u0**2) / (2.0 * G0 * fa * fhv * 778.16)

    # ---------- SI outputs + derived efficiencies ----------
    Fs = fnet * LBF_S_PER_LBM_TO_N_S_PER_KG          # N s/kg  (= "Fn/air")
    U = u0 * 0.3048
    tsfc_kgNhr = sfc * SFC_TO_KG_PER_N_HR
    tsfc_si = tsfc_kgNhr / 3600.0                    # kg/(N s)
    QR = E["fhv_kJkg"] * 1e3
    eta_o = U / (tsfc_si * QR) if U > 0 else 0.0
    eta_p = eta_o / eteng if U > 0 else 0.0
    mdot = eair * 0.453592
    return dict(M0=M0, alt_m=alt_m, U=U, F_N=Fs * mdot, mdot=mdot, Fs=Fs,
                TSFC_kgNhr=tsfc_kgNhr, TSFC=tsfc_si, f=fa, eta_th=eteng, eta_p=eta_p,
                eta_o=eta_o, u9=uexit * 0.3048, T9_K=t8 / 1.8, P9_kPa=pexit * 6.89476,
                EPR=epr, ETR=etr, NPR=npr, M2=m2, CPR=prat3, Tt3=tt3 / 1.8, Tt5=tt5 / 1.8,
                fuel_kghr=tsfc_kgNhr * Fs * mdot, choked=npr > 1.893)


if __name__ == "__main__":
    r = enginesim(0.0, 0.0, J85_MODEL)
    print("EngineSim J85 model, SLS (compare with the applet screenshot):")
    for k in ["F_N", "mdot", "Fs", "TSFC_kgNhr", "f", "eta_th", "u9", "T9_K",
              "P9_kPa", "EPR", "ETR", "M2", "fuel_kghr"]:
        print(f"  {k:12s} {r[k]:.4g}")
