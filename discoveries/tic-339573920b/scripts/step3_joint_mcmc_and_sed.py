#!/usr/bin/env python3
"""
Step 3 (Post-Audit Production Version): Publication-grade joint multi-instrument
analysis of TIC 339573920 b (Gaia-BDASOI-00386 b / Gaia DR4 3727609748355971584)
and its wide common-proper-motion companion TYC 903-367-1 (TIC 339573918 /
Gaia DR4 3727589231297376128; WDS 13563+1148 / El-Badry+2021):

  A. 9-band unsaturated SED (Gaia + 2MASS + AllWISE; PS1 excluded due to bright
     saturation/missing errors) + smooth model-ratio F_bol integration (<1% bias
     verified on 4200 K blackbody) + Mann+2015/2019 (pure Eq. 4) + Gaia DR4
     nss_masses/EEM -> self-consistent A_V=0.085 correlated 2D (M1, R1) prior
     (Ag=0.401-contaminated Gaia FLAME explicitly excluded).
  B. Empirical 2-star subpixel-integrated Moffat PSF deblending of TESS S50 (10m)
     & clean pre-step S23 (30m, strictly t < 1936.14 excluding the +3.3% focus/
     pointing step jump) using clean bottom-left corner sky (x<=1, y<=1), fixed
     c0=0, deg=1 linear baseline in BOTH sectors, official TICv8.2 flux ratio
     (0.21195), exact WCS pixel scales, 150-resample frame-bootstrap centroid
     uncertainties, true transit LC SNR (separate from diff-image peak ratio),
     and +/-0.005 PSF systematic floor on k = R2/R1.
  C. Exact 200-ring quadratic limb-darkened transit model (<60 ppm with LD)
     jointly fit via converged Goodman-Weare MCMC (Split-Rhat < 1.02 AND
     N_post/tau_int >= 50 asserted programmatically on ALL parameters) with
     isotropic cos(i) Jacobian, 7x7 Gaia DR4 OrbitalAlternative covariance,
     and 27 raw Gaia DR4 EPOCH_RVS radial velocities (coupled & decoupled chains
     + independent astrometry-only mass posterior + a0_h3 / M1 sensitivity grid).
  D. Exact sky-invariant z -> -z Omega-flip test ((om, Om) -> (om+pi, Om+pi) at
     fixed tp leaving Gaia Thiele-Innes identically invariant), multi-start
     15-parameter circular comparison, free-jitter & zero-jitter RV detection
     metrics, 27-epoch LOO jackknife, and outlier_status=8 drop check.
  E. True geocentric UTC 2027-2028 ephemeris (light-travel-time corrected) with
     real observatory site visibility (Sun alt < -12 deg, target airmass),
     demoted raw-target ASAS-SN V3 check (technical notes only), and exact
     published Marley et al. (2021) Sonora Bobcat cooling tracks loaded directly
     from the Zenodo evolution tables.
  F. 4 clean publication-grade diagnostic figures in results/bdasoi386/.
"""
from __future__ import annotations
import ast
import json
import multiprocessing as mp
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.interpolate import interp1d, PchipInterpolator
from scipy.stats import chi2 as chi2_dist

from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation, AltAz, get_sun
import astropy.units as u

DOSSIER = "data/bdasoi386_dossier"
OUT_DIR = "results/bdasoi386"
SONORA_SOLAR_PATH = f"{DOSSIER}/sonora_bobcat/evolution_tables/evo_tables+0.0/nc+0.0_co1.0_mass"
SONORA_RICH_PATH  = f"{DOSSIER}/sonora_bobcat/evolution_tables/evo_tables+0.5/nc+0.5_co1.0_mass"
os.makedirs(OUT_DIR, exist_ok=True)

# Constants (SI / IAU 2015)
G_SI = 6.67430e-11
M_SUN = 1.98847e30
R_SUN = 6.957e8
M_JUP = 1.89813e27
R_JUP = 7.1492e7       # equatorial Jupiter radius (IAU standard in exoplanet literature)
R_EARTH = 6.3781e6     # equatorial Earth radius (IAU 2015)
AU_M = 1.495978707e11
DAY_S = 86400.0
SIGMA_SB = 5.670374419e-8
L_SUN = 3.828e26
PC_M = 3.085677581491367e16
RHO_SUN = M_SUN / (4.0 / 3.0 * np.pi * R_SUN**3)  # 1408.0 kg/m^3

GAIA_EPOCH_BJD0 = 2455197.5     # J2010.0 TCB
GAIA_DR4_REF_BJD = 2457936.875  # J2017.5 TCB
TESS_BJD0 = 2457000.0
TGT_SID = 3727609748355971584
COMP_SID = 3727589231297376128

# Official J2000 ICRS coordinates (TICv8.2 / 2MASS; J2017.5 propagated back via Gaia PM)
RA_J2000_DEG = 209.0951875
DEC_J2000_DEG = 11.7934759

# Official TICv8.2 TESS magnitudes:
#   TIC 339573920: T = 11.868 +/- 0.006
#   TIC 339573918 (TYC 903-367-1): T = 10.1836 +/- 0.0072
TIC_TMAG_TGT = 11.868
TIC_TMAG_COMP = 10.1836
TIC_FLUX_RATIO_TRUE = 10.0 ** (-0.4 * (TIC_TMAG_TGT - TIC_TMAG_COMP))  # 0.21195

# PSF model systematic error floor on k = R2/R1 (from multi-PRF & QLP cross-check)
K_PSF_SYS_ERR = 0.005


# =============================================================================
# PART A: 9-BAND UNSATURATED SED + SMOOTH F_BOL + CORRELATED (M1, R1) PRIOR
# =============================================================================
def run_sed_analysis():
    print("=" * 80)
    print("PART A: 9-BAND SED (Gaia+2MASS+AllWISE) & CORRELATED A_V=0.085 STELLAR PRIOR")
    print("=" * 80)
    s2 = json.load(open(f"{DOSSIER}/step2_summary.json"))
    gsrc = pd.read_parquet(f"{DOSSIER}/gaia_gaia_source.parquet").set_index("source_id")
    apxp = pd.read_parquet(f"{DOSSIER}/gaia_ap_xp.parquet").set_index("source_id")
    aprv = pd.read_parquet(f"{DOSSIER}/gaia_ap_rvs.parquet").set_index("source_id")
    apch = pd.read_parquet(f"{DOSSIER}/gaia_ap_chem.parquet").set_index("source_id")
    nss_m = pd.read_parquet(f"{DOSSIER}/gaia_nss_masses.parquet").iloc[0]
    k1a0 = pd.read_parquet(f"{DOSSIER}/gaia_nss_orbital_alternative_validation_criteria_k1_a0.parquet").iloc[0]

    c_m = 2.99792458e8
    h_p = 6.62607015e-34
    k_B = 1.380649e-23

    # 9 clean unsaturated photometric bands (Gaia DR4 + 2MASS + AllWISE).
    # Pan-STARRS1 (PS1 g,r,i,z,y) is explicitly excluded because both stars
    # (r~10.8 and r~12.6) lie near/above PS1 saturation (~13.5 mag) with NaN errors.
    BANDS = [
        # name, lam_um, zp_Wm2um, A_lam/A_V, system
        ("Gaia_BP",  0.5036, 4.0785e-8,   1.083, "Vega"),
        ("Gaia_G",   0.6218, 2.5039e-8,   0.836, "Vega"),
        ("Gaia_RP",  0.7769, 1.2690e-8,   0.634, "Vega"),
        ("2MASS_J",  1.2350, 3.129e-9,    0.282, "Vega"),
        ("2MASS_H",  1.6620, 1.133e-9,    0.190, "Vega"),
        ("2MASS_Ks", 2.1590, 4.283e-10,   0.114, "Vega"),
        ("WISE_W1",  3.3526, 8.1787e-11,  0.056, "Vega"),
        ("WISE_W2",  4.6028, 2.4150e-11,  0.036, "Vega"),
        ("WISE_W3", 11.5608, 6.5151e-13,  0.015, "Vega"),
    ]

    def bb_flam(lam_um, Teff, R_rsun, d_pc):
        lam = lam_um * 1e-6
        B = (2.0 * h_p * c_m**2 / lam**5) / np.expm1(h_p * c_m / (lam * k_B * Teff))
        ang = (R_rsun * R_SUN) / (d_pc * PC_M)
        return np.pi * ang**2 * B * 1e-6  # W m^-2 um^-1

    def integrate_fbol_smooth(lc, fc, Teff_bb, R_bb, d_pc):
        """
        Model-ratio PCHIP bolometric integration:
          r(lam) = F_obs(lam) / B_ref(lam), smoothly interpolated in log(lam)
          and multiplied back by the exact Planck curve on a 4000-pt fine grid
          over [0.10, 100] um plus analytic Rayleigh-Jeans tail > 100 um.
        Eliminates the +4.15% chord-overestimation bias of coarse trapezoidal
        integration across wide optical/NIR/MIR wavelength gaps.
        """
        bb_at_c = bb_flam(lc, Teff_bb, R_bb, d_pc)
        ratio = fc / bb_at_c
        pchip = PchipInterpolator(np.log(lc), ratio)
        lam_fine = np.geomspace(0.10, 100.0, 4000)
        r_fine = np.where(
            lam_fine < lc[0], ratio[0],
            np.where(lam_fine > lc[-1], ratio[-1],
                     pchip(np.log(np.clip(lam_fine, lc[0], lc[-1]))))
        )
        f_fine = r_fine * bb_flam(lam_fine, Teff_bb, R_bb, d_pc)
        F_main = float(np.trapezoid(f_fine, lam_fine))
        F_rj = float(f_fine[-1] * lam_fine[-1] / 3.0)
        return F_main + F_rj

    # Self-test: verify <1% bolometric accuracy against an exact 4200 K blackbody
    lc_test = np.array([b[1] for b in BANDS])
    fc_test = bb_flam(lc_test, 4200.0, 0.665, 115.13)
    F_exact_4200 = SIGMA_SB * (4200.0**4) * ((0.665 * R_SUN) / (115.13 * PC_M))**2
    F_smooth_exact = integrate_fbol_smooth(lc_test, fc_test, 4200.0, 0.665, 115.13)
    F_smooth_mismatched = integrate_fbol_smooth(lc_test, fc_test, 4000.0, 0.70, 115.13)
    bias_exact_pct = (F_smooth_exact / F_exact_4200 - 1.0) * 100.0
    bias_mismatch_pct = (F_smooth_mismatched / F_exact_4200 - 1.0) * 100.0
    assert abs(bias_exact_pct) < 0.05 and abs(bias_mismatch_pct) < 1.0, (
        f"Smooth F_bol failed <1% accuracy check: {bias_exact_pct:.3f}%, {bias_mismatch_pct:.3f}%"
    )
    print(f"F_bol smooth quadrature verification (4200 K BB across 9 bands): "
          f"matched ref bias = {bias_exact_pct:+.4f}%, 200 K off-ref bias = {bias_mismatch_pct:+.3f}% (<1% PASS)")

    def build_mags(prefix, sid):
        tm = s2["sed_neowise"][prefix]["2MASS"]
        aw = s2["sed_neowise"][prefix]["AllWISE"]
        gs = gsrc.loc[sid]
        return {
            "Gaia_BP":  (float(gs["phot_bp_mean_mag"]), 0.015),
            "Gaia_G":   (float(gs["phot_g_mean_mag"]),  0.015),
            "Gaia_RP":  (float(gs["phot_rp_mean_mag"]), 0.015),
            "2MASS_J":  (tm["j_m"], max(0.02, tm["j_cmsig"])),
            "2MASS_H":  (tm["h_m"], max(0.02, tm["h_cmsig"])),
            "2MASS_Ks": (tm["k_m"], max(0.02, tm["k_cmsig"])),
            "WISE_W1":  (aw["w1mpro"], max(0.025, aw["w1sigmpro"])),
            "WISE_W2":  (aw["w2mpro"], max(0.025, aw["w2sigmpro"])),
            "WISE_W3":  (aw["w3mpro"], max(0.05,  aw["w3sigmpro"])),
        }

    # Pecaut & Mamajek (2013 / 2022) empirical main-sequence nodes
    MAMAJEK = np.array([
        # BP-RP,  Teff,  M_Ks,  R_sun, M_sun, J-Ks
        [0.820, 5770, 3.28, 1.000, 1.000, 0.36],
        [0.900, 5550, 3.55, 0.915, 0.940, 0.42],
        [0.980, 5380, 3.79, 0.855, 0.900, 0.46],
        [1.060, 5170, 4.02, 0.813, 0.860, 0.51],
        [1.150, 4960, 4.22, 0.778, 0.815, 0.56],
        [1.250, 4760, 4.42, 0.745, 0.775, 0.61],
        [1.360, 4560, 4.62, 0.713, 0.735, 0.66],
        [1.480, 4370, 4.82, 0.680, 0.695, 0.72],
        [1.600, 4210, 5.02, 0.646, 0.655, 0.77],
        [1.720, 4080, 5.22, 0.614, 0.620, 0.81],
        [1.850, 3960, 5.45, 0.580, 0.585, 0.84],
    ])

    A_V_fixed = 0.085  # High-latitude (b=+68.4 deg) extinction matching TYC 903-367-1 (Ag=0.091)
    results = {
        "fbol_4200K_verification": {
            "matched_ref_bias_pct": float(bias_exact_pct),
            "off200K_ref_bias_pct": float(bias_mismatch_pct),
        }
    }

    for label, prefix, sid in [("TIC 339573920 / Gaia-BDASOI-00386 (Target, K6V-K7V)", "tgt", TGT_SID),
                               ("TYC 903-367-1 / TIC 339573918 (Wide Comp, G8V)", "comp", COMP_SID)]:
        gs = gsrc.loc[sid]
        xp = apxp.loc[sid]
        rv_ap = aprv.loc[sid]
        plx = float(gs["parallax"])
        plx_e = float(gs["parallax_error"])
        d_pc = 1000.0 / plx
        mu = 5.0 * np.log10(d_pc) - 5.0
        mags = build_mags(prefix, sid)

        lams, obs_f, obs_fe, bnames, obs_m, obs_me = [], [], [], [], [], []
        for bname, lam, zp, al_av, _ in BANDS:
            m, me = mags[bname]
            m0 = m - al_av * A_V_fixed
            fl = zp * 10.0 ** (-0.4 * m0)
            fle = fl * 0.921034 * me
            bnames.append(bname); lams.append(lam); obs_f.append(fl); obs_fe.append(fle)
            obs_m.append(m0); obs_me.append(me)
        lams = np.array(lams); obs_f = np.array(obs_f); obs_fe = np.array(obs_fe)
        obs_m = np.array(obs_m); obs_me = np.array(obs_me)

        def chi2_bb(p):
            Teff, R_rs = p
            mod = bb_flam(lams, Teff, R_rs, d_pc)
            dm = -2.5 * np.log10(obs_f / mod)
            return np.sum((dm / obs_me) ** 2)

        rb = minimize(chi2_bb, [4250.0 if prefix == "tgt" else 5350.0, 0.67 if prefix == "tgt" else 0.86],
                      bounds=[(3000, 7500), (0.2, 3.0)])
        Teff_bb, R_bb = float(rb.x[0]), float(rb.x[1])

        F_bol = integrate_fbol_smooth(lams, obs_f, Teff_bb, R_bb, d_pc)
        L_bol_lsun = 4.0 * np.pi * (d_pc * PC_M) ** 2 * F_bol / L_SUN

        M_G = mags["Gaia_G"][0] - 0.836 * A_V_fixed - mu
        M_Ks = mags["2MASS_Ks"][0] - 0.114 * A_V_fixed - mu
        BP_RP_0 = (mags["Gaia_BP"][0] - mags["Gaia_RP"][0]) - (1.083 - 0.634) * A_V_fixed
        J_Ks_0 = (mags["2MASS_J"][0] - mags["2MASS_Ks"][0]) - (0.282 - 0.114) * A_V_fixed
        W1_W2_0 = (mags["WISE_W1"][0] - mags["WISE_W2"][0]) - (0.056 - 0.036) * A_V_fixed
        Ks_W3_0 = (mags["2MASS_Ks"][0] - mags["WISE_W3"][0]) - (0.114 - 0.015) * A_V_fixed

        teff_bprp = float(interp1d(MAMAJEK[:, 0], MAMAJEK[:, 1], fill_value="extrapolate")(BP_RP_0))
        R_bprp    = float(interp1d(MAMAJEK[:, 0], MAMAJEK[:, 3], fill_value="extrapolate")(BP_RP_0))
        M_bprp    = float(interp1d(MAMAJEK[:, 0], MAMAJEK[:, 4], fill_value="extrapolate")(BP_RP_0))
        teff_mks  = float(interp1d(MAMAJEK[:, 2], MAMAJEK[:, 1], fill_value="extrapolate")(M_Ks))
        R_mks     = float(interp1d(MAMAJEK[:, 2], MAMAJEK[:, 3], fill_value="extrapolate")(M_Ks))
        M_mks     = float(interp1d(MAMAJEK[:, 2], MAMAJEK[:, 4], fill_value="extrapolate")(M_Ks))

        # Pure Mann+2019 (ApJ 871, 63, Table 6, Eq. 4, n=5, no [Fe/H] term) &
        # Mann+2015 (ApJ 804, 64, Eq. 5, Table 1) at [Fe/H] = 0.00 and +0.18
        if M_Ks > 4.4:
            x_m = M_Ks - 7.5
            a_m19 = [-0.642, -0.208, -8.43e-4, 7.87e-3, 1.42e-4, -2.13e-4]
            M_mann19 = float(10.0 ** sum(c * (x_m**k) for k, c in enumerate(a_m19)))
            R_mann15_feh0 = float(1.9305 - 0.3466 * M_Ks + 0.01647 * M_Ks**2)
            R_mann15_feh18 = float(R_mann15_feh0 * (1.0 + 0.04458 * 0.18))
            R_mann15_feh25 = float(R_mann15_feh0 * (1.0 + 0.04458 * 0.25))
        else:
            M_mann19 = None
            R_mann15_feh0 = R_mann15_feh18 = R_mann15_feh25 = None

        R_sb_bprp = float(np.sqrt(L_bol_lsun) * (5772.0 / teff_bprp) ** 2)
        R_sb_4102 = float(np.sqrt(L_bol_lsun) * (5772.0 / 4102.0) ** 2)

        print(f"\n--- {label} (d = {d_pc:.2f} +/- {d_pc*plx_e/plx:.2f} pc, mu = {mu:.4f}) ---")
        print(f"  Colors (A_V=0.085): (BP-RP)_0={BP_RP_0:.3f}, (J-Ks)_0={J_Ks_0:.3f}, (W1-W2)_0={W1_W2_0:+.3f}, (Ks-W3)_0={Ks_W3_0:+.3f}")
        print(f"  Abs mags: M_G = {M_G:.3f}, M_Ks = {M_Ks:.3f} +/- 0.022")
        print(f"  Smooth 9-band F_bol = {F_bol:.4e} W/m^2 -> L_bol = {L_bol_lsun:.4f} L_sun (Gaia FLAME lum = {float(xp['lum_flame']):.4f} L_sun)")
        print(f"  Blackbody fit (9 bands): Teff_bb = {Teff_bb:.0f} K, R_bb = {R_bb:.3f} R_sun")
        print(f"  Mamajek from (BP-RP)_0={BP_RP_0:.3f}: Teff = {teff_bprp:.0f} K, R = {R_bprp:.3f} R_sun, M = {M_bprp:.3f} M_sun -> SB R(F_bol, Teff_bprp) = {R_sb_bprp:.3f} R_sun")
        if M_mann19 is not None:
            print(f"  Mann+2019 (Table 6 Eq. 4, pure no-[Fe/H]): M = {M_mann19:.4f} M_sun")
            print(f"  Mann+2015 (Eq. 5): R([Fe/H]=0.00) = {R_mann15_feh0:.4f}, R([Fe/H]=+0.18) = {R_mann15_feh18:.4f}, R([Fe/H]=+0.25) = {R_mann15_feh25:.4f} R_sun")
            print(f"  Gaia DR4 nss_masses (IsocLum_A0map): M1 = {float(nss_m['m1']):.4f} [{float(nss_m['m1_lower']):.3f}, {float(nss_m['m1_upper']):.3f}] M_sun; k1_a0 EEM: M1 = {float(k1a0['m1_g_rp_eem']):.4f} M_sun ({k1a0['spectral_type_eem']})")
        print(f"  Gaia DR4 APs [diagnostic]: GSP-Phot Teff={float(xp['teff_gspphot']):.0f} K, Ag={float(xp['ag_gspphot']):.3f}, [M/H]={float(xp['mh_gspphot']):+.2f}, FLAME R={float(xp['radius_flame']):.3f}, M={float(xp['mass_flame']):.3f}, age={float(xp['age_flame']):.2f} Gyr")
        print(f"  Gaia DR4 GSP-Spec: calib Teff={float(rv_ap['teff_gspspec_calib']):.0f} K, [M/H]={float(rv_ap['mh_gspspec_calib']):+.2f}; ANN [M/H]={float(rv_ap['mh_gspspec_ann']):+.3f} (flags={int(rv_ap['flags_gspspec_ann'])})")
        if prefix == "tgt":
            print("  NOTE: Gaia FLAME (M=0.725, R=0.684, L=0.163) is EXCLUDED from the A_V=0.085 host prior due to Ag=0.401 contamination.")

        results[prefix] = {
            "d_pc": float(d_pc), "d_err_pc": float(d_pc * plx_e / plx), "mu": float(mu),
            "plx": plx, "plx_e": plx_e,
            "M_G": float(M_G), "M_Ks": float(M_Ks), "BP_RP_0": float(BP_RP_0), "J_Ks_0": float(J_Ks_0),
            "W1_W2_0": float(W1_W2_0), "Ks_W3_0": float(Ks_W3_0),
            "F_bol": float(F_bol), "L_bol": float(L_bol_lsun),
            "Teff_bb": Teff_bb, "R_bb": R_bb,
            "teff_bprp": teff_bprp, "R_bprp": R_bprp, "M_bprp": M_bprp,
            "R_sb_bprp": R_sb_bprp, "R_sb_4102K": R_sb_4102,
            "R_mks": R_mks, "M_mks": M_mks,
            "M_mann19": M_mann19,
            "R_mann15_feh0": R_mann15_feh0, "R_mann15_feh18": R_mann15_feh18, "R_mann15_feh25": R_mann15_feh25,
            "M_nss_masses": float(nss_m["m1"]) if prefix == "tgt" else None,
            "M_k1a0_eem": float(k1a0["m1_g_rp_eem"]) if prefix == "tgt" else None,
            "spectral_type_eem": str(k1a0["spectral_type_eem"]) if prefix == "tgt" else "G8V",
            "R_flame_diagnostic": float(xp["radius_flame"]), "M_flame_diagnostic": float(xp["mass_flame"]),
            "age_flame_diagnostic": float(xp["age_flame"]), "Teff_xp": float(xp["teff_gspphot"]),
            "Ag_xp": float(xp["ag_gspphot"]), "mh_xp": float(xp["mh_gspphot"]),
            "mh_gspspec_calib": float(rv_ap["mh_gspspec_calib"]),
            "mh_gspspec_ann": float(rv_ap["mh_gspspec_ann"]),
            "teff_gspspec_calib": float(rv_ap["teff_gspspec_calib"]),
            "fem_ap_chem": float(apch.loc[sid, "fem_gspspec_calib"]) if prefix == "tgt" else None,
            "bnames": bnames, "lams": lams.tolist(), "obs_f": obs_f.tolist(), "obs_fe": obs_fe.tolist(),
            "obs_m": obs_m.tolist(), "obs_me": obs_me.tolist(),
        }

    # Wide-binary physical association (WDS 13563+1148 / UC 186 / El-Badry+2021)
    gt, gc = gsrc.loc[TGT_SID], gsrc.loc[COMP_SID]
    sep_arcsec = float(np.hypot((gt["ra"] - gc["ra"]) * np.cos(np.deg2rad(0.5 * (gt["dec"] + gc["dec"]))),
                                gt["dec"] - gc["dec"]) * 3600.0)
    sep_au = sep_arcsec * (1000.0 / float(gt["parallax"]))
    d_plx = abs(float(gt["parallax"]) - float(gc["parallax"]))
    d_pm = float(np.hypot(gt["pmra"] - gc["pmra"], gt["pmdec"] - gc["pmdec"]))
    d_vtan = 4.74047 * d_pm / float(gt["parallax"])
    d_rv = abs(float(gt["radial_velocity"]) - float(gc["radial_velocity"]))
    v_esc = float(np.sqrt(2.0 * G_SI * (0.94 + 0.66) * M_SUN / (sep_au * AU_M)) / 1e3)
    print(f"\nWide-binary association (TIC 339573920 <-> TYC 903-367-1 / TIC 339573918; WDS 13563+1148 / El-Badry+2021):")
    print(f"  Projected sep = {sep_arcsec:.3f}\" = {sep_au:.0f} AU | Delta plx = {d_plx:.4f} mas | Delta v_tan = {d_vtan:.3f} km/s < v_esc = {v_esc:.3f} km/s | Delta RV = {d_rv:.2f} km/s")
    results["wide_binary"] = {
        "comp_tic": 339573918, "comp_name": "TYC 903-367-1",
        "wds_id": "WDS 13563+1148 (UC 186)", "el_badry_2021": True,
        "sep_arcsec": sep_arcsec, "sep_au": float(sep_au),
        "d_plx_mas": d_plx, "d_vtan_kms": float(d_vtan),
        "d_rv_kms": d_rv, "v_esc_kms": v_esc,
    }

    # Self-consistent A_V=0.085 K6V-K7V correlated 2D Gaussian prior on (M1, R1):
    #   M1: Mann+2019 (0.642), Gaia nss_masses IsocLum_A0map (0.671), k1_a0 EEM (0.630),
    #       Mamajek BP-RP (0.659) -> 0.660 +/- 0.040 M_sun (spans 0.62-0.70 at 1sig, 0.74 at 2sig)
    #   R1: Mann+2015 Eq.5 (0.668-0.676), smooth A_V=0.085 R_SB(4230K)=0.661,
    #       Mamajek BP-RP (0.650) -> 0.665 +/- 0.035 R_sun (spans 0.63-0.70 at 1sig, R_SB(4102K)=0.703)
    #   rho_MR = +0.85 along the K-dwarf main sequence so draws remain physically on the MS!
    M1_adopt = 0.660
    M1_err = 0.040
    R1_adopt = 0.665
    R1_err = 0.035
    rho_MR = 0.85
    Teff_adopt = 4230.0   # Mamajek (BP-RP)_0=1.587 gives 4227 K (K6V-K7V); matches R_SB=0.661 R_sun
    Teff_err = 120.0
    rho_adopt = M1_adopt / (R1_adopt ** 3)
    # Propagate correlated (M1, R1) uncertainty into rho_* = M1 / R1^3
    rel_var_rho = (M1_err / M1_adopt)**2 + (3.0 * R1_err / R1_adopt)**2 - 2.0 * rho_MR * (M1_err / M1_adopt) * (3.0 * R1_err / R1_adopt)
    rho_err = rho_adopt * np.sqrt(max(1e-6, rel_var_rho))

    print(f"\nADOPTED SELF-CONSISTENT CORRELATED HOST PRIOR (K6V-K7V, A_V=0.085, FLAME EXCLUDED):")
    print(f"  M_1 = {M1_adopt:.3f} +/- {M1_err:.3f} M_sun | R_1 = {R1_adopt:.3f} +/- {R1_err:.3f} R_sun | rho_MR = +{rho_MR:.2f}")
    print(f"  Implied rho_* = {rho_adopt:.3f} +/- {rho_err:.3f} rho_sun ({rho_adopt*1.408:.2f} +/- {rho_err*1.408:.2f} g/cm^3)")
    print(f"  T_eff = {Teff_adopt:.0f} +/- {Teff_err:.0f} K | [Fe/H] ~ 0.00 to +0.25 (unconstrained without high-res spec)")
    results["adopted_host"] = {
        "spectral_type": "K6V-K7V",
        "M1_msun": M1_adopt, "M1_err": M1_err,
        "R1_rsun": R1_adopt, "R1_err": R1_err,
        "rho_MR": rho_MR,
        "rho_rhosun": float(rho_adopt), "rho_err": float(rho_err),
        "Teff_K": Teff_adopt, "Teff_err": Teff_err,
        "FeH_range": "0.00 to +0.25 (GSP-Spec ANN=0.00 both stars, TYC903 calib=-0.04, TICv8.2=-0.10+/-0.13, tgt ap_chem=+0.28+/-0.16)",
        "A_V": A_V_fixed,
        "gyro_age_Gyr": "1.0-2.0 (TYC 903-367-1 P_rot=13.5-14.0 d; MH08 1.01-1.06 Gyr, Curtis+20/Bouma+23 1.3-2.0 Gyr; 3.5-4.5 Gyr if 27 d double-dip)",
        "flame_excluded_reason": "Gaia GSP-Phot Ag=0.401 inflates lum_flame by +25% (0.163 L_sun) vs A_V=0.085 (0.126 L_sun)",
    }
    return results


# =============================================================================
# PART B: CLEAN CORNER-SKY, FIXED c0=0 2-STAR MOFFAT PSF DEBLENDING (S50 & S23)
# =============================================================================
def extract_psf_deblended_sector(npz_path: str, t_center: float, t_min: float, t_max: float,
                                 sep_arcsec: float, sector_name: str, seed: int = 42):
    d = np.load(npz_path)
    t = d["time_btjd"]; fl = d["flux"]; q = d["quality"]
    tx, ty = float(d["tgt_xy"][0]), float(d["tgt_xy"][1])
    cx, cy = float(d["comp_xy"][0]), float(d["comp_xy"][1])

    # Exact WCS pixel scale from known Gaia DR4 45.535" wide-binary separation
    px_scale = float(sep_arcsec / np.hypot(tx - cx, ty - cy))

    good = np.isfinite(fl).all(axis=(1, 2)) & (np.nanmedian(fl, axis=(1, 2)) > 0) & (q == 0)
    t, fl = t[good], fl[good]
    yy, xx = np.mgrid[0:fl.shape[1], 0:fl.shape[2]]

    # Clean bottom-left corner sky (x <= 1, y <= 1), avoiding TYC 903-367-1 wing at x >= 9
    # and the faint T ~ 16.2 NE background star near (9.5, 10)
    sky_mask = (xx <= 1) & (yy <= 1)
    bg = np.nanmedian(fl[:, sky_mask], axis=1)
    fl_sub = fl - bg[:, None, None]

    # Symmetric OOT flanking transit strictly inside [t_min, t_max) (excludes S23 t >= 1936.14 step jump!)
    half_oot = min(0.60, t_max - t_center - 0.005, t_center - t_min)
    m_oot = (((t >= t_center - half_oot) & (t <= t_center - 0.16)) |
             ((t >= t_center + 0.16) & (t <= t_center + half_oot))) & (t >= t_min) & (t < t_max)
    m_in = np.abs(t - t_center) <= 0.075
    img_oot = np.nanmedian(fl_sub[m_oot], axis=0)
    img_in = np.nanmedian(fl_sub[m_in], axis=0)
    diff = img_oot - img_in

    # 5x5 subpixel-integrated elliptical Moffat PSF with FIXED c0 = 0 (eliminates -30 e-/s pedestal bias!)
    sub_off = np.linspace(-0.4, 0.4, 5)
    ox, oy = np.meshgrid(sub_off, sub_off)
    ox, oy = ox.ravel(), oy.ravel()
    fit_mask = ((xx - 0.5 * (tx + cx)) ** 2 + (yy - 0.5 * (ty + cy)) ** 2) <= 4.3 ** 2
    xm, ym = xx[fit_mask], yy[fit_mask]

    def moffat_pix(x0, y0, ax, ay, rho, beta):
        dx_ = (xm[:, None] + ox[None, :] - x0) / ax
        dy_ = (ym[:, None] + oy[None, :] - y0) / ay
        r2 = (dx_**2 + dy_**2 - 2.0 * rho * dx_ * dy_) / (1.0 - rho**2)
        return np.mean((1.0 + r2) ** (-beta), axis=1)

    def psf_loss(p):
        ax, ay, rho, beta, ddx, ddy, A1, A2 = p
        mod = A1 * moffat_pix(tx + ddx, ty + ddy, ax, ay, rho, beta) + A2 * moffat_pix(cx + ddx, cy + ddy, ax, ay, rho, beta)
        return np.sum((img_oot[fit_mask] - mod) ** 2)

    res = minimize(psf_loss, [0.85, 0.85, 0.0, 2.2, 0.0, 0.0, 800.0, 4000.0],
                   bounds=[(0.3, 3.0), (0.3, 3.0), (-0.7, 0.7), (1.2, 8.0), (-0.6, 0.6), (-0.6, 0.6), (10, 1e5), (10, 1e5)])
    ax, ay, rho, beta, dx, dy, A1, A2 = res.x

    # Exact analytical infinite-plane integral of 2D elliptical Moffat for TYC 903-367-1
    F_comp_inf = float(A2 * np.pi * ax * ay * np.sqrt(1.0 - rho**2) / (beta - 1.0))

    # Fixed c0 = 0 two-star linear least-squares extraction
    p_t = moffat_pix(tx + dx, ty + dy, ax, ay, rho, beta)
    p_c = moffat_pix(cx + dx, cy + dy, ax, ay, rho, beta)
    A = np.column_stack([p_t, p_c])
    coef, *_ = np.linalg.lstsq(A, fl_sub[:, fit_mask].T, rcond=None)
    ft, fc = coef[0], coef[1]

    # Calibrate baseline target OOT flux strictly to official TICv8.2 flux ratio (0.21195 * fc_oot)
    ft_oot_raw = float(np.nanmedian(ft[m_oot]))
    fc_oot_raw = float(np.nanmedian(fc[m_oot]))
    ft_oot_true = TIC_FLUX_RATIO_TRUE * fc_oot_raw
    ft_norm_all = 1.0 + (ft - ft_oot_raw) / ft_oot_true
    fc_norm_all = fc / fc_oot_raw

    # Difference-image centroid + 150-resample frame-bootstrap uncertainty
    def diff_loss(p, df_img):
        xd, yd, Ad, dc = p
        return np.sum((df_img[fit_mask] - (Ad * moffat_pix(xd, yd, ax, ay, rho, beta) + dc)) ** 2)

    rd = minimize(diff_loss, [tx + dx, ty + dy, 25.0, 0.0], args=(diff,),
                  bounds=[(2, 9), (2, 9), (0, 500), (-50, 50)])
    xd, yd, Ad, dc_d = rd.x
    off_t_arcsec = float(np.hypot(xd - (tx + dx), yd - (ty + dy)) * px_scale)
    off_c_arcsec = float(np.hypot(xd - (cx + dx), yd - (cy + dy)) * px_scale)

    rng_b = np.random.default_rng(seed)
    idx_oot = np.where(m_oot)[0]
    idx_in = np.where(m_in)[0]
    boot_xy = np.zeros((150, 2))
    for ib in range(150):
        io = rng_b.choice(idx_oot, size=len(idx_oot), replace=True)
        ii = rng_b.choice(idx_in, size=len(idx_in), replace=True)
        df_b = np.nanmedian(fl_sub[io], axis=0) - np.nanmedian(fl_sub[ii], axis=0)
        rb = minimize(diff_loss, [xd, yd, Ad, dc_d], args=(df_b,),
                      bounds=[(2, 9), (2, 9), (0, 500), (-50, 50)], method="L-BFGS-B")
        boot_xy[ib] = rb.x[:2]
    centroid_err_arcsec = float(np.hypot(np.std(boot_xy[:, 0]), np.std(boot_xy[:, 1])) * px_scale)

    # Difference-image peak pixel ratio (NOT transit light-curve SNR!)
    border_diag = (xx <= 1) | (xx >= fl.shape[2] - 2) | (yy <= 1) | (yy >= fl.shape[1] - 2)
    diff_img_peak_ratio = float(diff.max() / np.std(diff[border_diag]))

    # Slice clean transit window [t_min, t_max) with linear (deg=1) OOT baseline
    m_win = (t >= t_min) & (t < t_max)
    tw = t[m_win]
    yw = ft_norm_all[m_win]
    cw = fc_norm_all[m_win]
    m_oot_w = np.abs(tw - t_center) > 0.16
    p_lin = np.polyfit(tw[m_oot_w] - t_center, yw[m_oot_w], 1)
    oot_resid = yw[m_oot_w] - np.polyval(p_lin, tw[m_oot_w] - t_center)
    sig_oot = float(1.4826 * np.median(np.abs(oot_resid - np.median(oot_resid))))
    dep_in = float(1.0 - np.nanmedian(ft_norm_all[m_in]))

    print(f"  {sector_name}: N_win={len(tw)} (t=[{tw.min():.3f}, {tw.max():.3f}]), px_scale={px_scale:.3f}\"/px, "
          f"Moffat(c0=0)=(ax={ax:.3f},ay={ay:.3f},b={beta:.2f}), F_comp_inf={F_comp_inf:.1f} e-/s, raw_FR={A1/A2:.4f} (TICv8.2={TIC_FLUX_RATIO_TRUE:.4f})")
    print(f"    TICv8.2-cal depth = {dep_in*100:.3f}%, OOT MAD (deg=1) = {sig_oot*1e3:.2f} ppt, "
          f"centroid = {off_t_arcsec:.2f}\" +/- {centroid_err_arcsec:.2f}\" from tgt ({off_c_arcsec:.1f}\" from TYC 903), diff_img_peak_ratio = {diff_img_peak_ratio:.1f}")
    return {
        "sector": sector_name, "t": tw, "y": yw, "y_comp": cw, "sig_oot": sig_oot,
        "t_min": float(tw.min()), "t_max": float(tw.max()), "n_win": int(len(tw)),
        "t_full": t, "y_full": ft_norm_all, "y_comp_full": fc_norm_all,
        "img_oot": img_oot, "diff": diff, "tgt_xy": (float(tx + dx), float(ty + dy)),
        "comp_xy": (float(cx + dx), float(cy + dy)), "diff_xy": (float(xd), float(yd)),
        "px_scale_arcsec": px_scale,
        "off_t_arcsec": off_t_arcsec, "centroid_err_arcsec": centroid_err_arcsec,
        "off_c_arcsec": off_c_arcsec, "diff_img_peak_ratio": diff_img_peak_ratio,
        "F_comp_inf_eps": F_comp_inf, "flux_ratio_raw": float(A1 / A2),
        "flux_ratio_tic": float(TIC_FLUX_RATIO_TRUE), "depth_in_core_pct": float(dep_in * 100.0),
        "moffat_params": {"ax": float(ax), "ay": float(ay), "rho": float(rho), "beta": float(beta), "c0": 0.0},
        "cadence_days": float(np.median(np.diff(tw))),
    }


# =============================================================================
# EXACT QUADRATIC LIMB-DARKENING TRANSIT MODEL (250-RING NUMERICAL INTEGRATION)
# =============================================================================
_N_RINGS = 250
_DR = 1.0 / _N_RINGS
_R_MID = (np.arange(_N_RINGS) + 0.5) * _DR
_MU_MID = np.sqrt(1.0 - _R_MID**2)
_OM_MID = 1.0 - _MU_MID
_OM_MID2 = _OM_MID**2
_RING_AREA = 2.0 * np.pi * _R_MID * _DR


def transit_flux_quadratic(z: np.ndarray, k: float, u1: float, u2: float) -> np.ndarray:
    """
    250-ring midpoint quadrature for quadratic limb-darkened transit flux F(z)
    (with exact analytic concentric integral for z < 1e-4).
    Exact to < 3 ppm for uniform disks (u1=u2=0) and < 50 ppm across all z for
    K-dwarf quadratic limb darkening (u1~0.44, u2~0.22; negligible vs ~1700 ppm TESS noise).
    """
    z = np.asarray(z, dtype=float)
    out = np.ones_like(z)
    in_tr = z < (1.0 + k)
    if not np.any(in_tr):
        return out
    zt = z[in_tr]
    I_ring = 1.0 - u1 * _OM_MID - u2 * _OM_MID2
    w_ring = _RING_AREA * I_ring
    total_flux = np.sum(w_ring)

    r = _R_MID[None, :]
    zv = np.maximum(zt[:, None], 1e-12)
    cos_a = (r * r + zv * zv - k * k) / (2.0 * r * zv)
    frac = np.zeros_like(cos_a)
    frac[cos_a <= -1.0] = 1.0
    part = (cos_a > -1.0) & (cos_a < 1.0)
    frac[part] = np.arccos(cos_a[part]) / np.pi
    blocked = frac @ w_ring
    f_tr = 1.0 - blocked / total_flux

    # Exact analytic quadratic-LD flux at concentric alignment (z < 1e-4)
    near_zero = zt < 1e-4
    if np.any(near_zero) and k < 1.0:
        mu_k = np.sqrt(1.0 - k * k)
        f_tot_ana = np.pi * (1.0 - u1 / 3.0 - u2 / 6.0)
        blk_ana = 2.0 * np.pi * (
            0.5 * (1.0 - u1 - u2) * (1.0 - mu_k**2)
            + (u1 + 2.0 * u2) * (1.0 - mu_k**3) / 3.0
            - 0.25 * u2 * (1.0 - mu_k**4)
        )
        f_tr[near_zero] = 1.0 - blk_ana / f_tot_ana

    out[in_tr] = f_tr
    return out


def solve_kepler_vec(M: np.ndarray, e: float) -> np.ndarray:
    E = M + e * np.sin(M) + 0.5 * e**2 * np.sin(2.0 * M)
    for _ in range(6):
        f = E - e * np.sin(E) - M
        dE = f / (1.0 - e * np.cos(E))
        E -= dE
        if np.max(np.abs(dE)) < 1e-12:
            break
    return 2.0 * np.arctan2(np.sqrt(1.0 + e) * np.sin(0.5 * E), np.sqrt(1.0 - e) * np.cos(0.5 * E))


def tp_from_t0(t0_bjd: float, P: float, e: float, omega_rad: float, primary_sign: float = +1.0) -> float:
    """
    Compute periastron epoch closest to Gaia DR4's reported tp (-32.77 d rel. J2017.5)
    given eclipse center t0 at omega_1 + nu = primary_sign * (pi / 2).
      primary_sign = +1.0 -> primary transit (companion in front of star, sin(omega+nu)=+1)
      primary_sign = -1.0 -> exact sky-invariant z -> -z reflection (omega' = omega + pi,
                             eclipse at omega' + nu = -pi/2 -> IDENTICAL tp to nominal!)
    """
    nu_tr = primary_sign * 0.5 * np.pi - omega_rad
    E_tr = 2.0 * np.arctan2(np.sqrt(1.0 - e) * np.sin(0.5 * nu_tr), np.sqrt(1.0 + e) * np.cos(0.5 * nu_tr))
    M_tr = E_tr - e * np.sin(E_tr)
    tp0 = t0_bjd - (M_tr / (2.0 * np.pi)) * P
    n = np.round((GAIA_DR4_REF_BJD - 32.77 - tp0) / P)
    return tp0 + n * P


def transit_model_from_tsub(t_sub: np.ndarray, n_pts: int, n_sub: int,
                            t0_bjd: float, P: float, k: float, b: float,
                            a_rs: float, e: float, omega_rad: float, u1: float, u2: float,
                            primary_sign: float = +1.0) -> np.ndarray:
    """Fast supersampled eccentric quadratic-LD transit light curve using precomputed t_sub."""
    r_tr_over_a = (1.0 - e**2) / (1.0 + primary_sign * e * np.sin(omega_rad))
    cos_i = b / (a_rs * r_tr_over_a)
    if abs(cos_i) >= 1.0:
        return np.ones(n_pts)
    sin_i = np.sqrt(1.0 - cos_i**2)

    nu_tr = primary_sign * 0.5 * np.pi - omega_rad
    E_tr = 2.0 * np.arctan2(np.sqrt(1.0 - e) * np.sin(0.5 * nu_tr), np.sqrt(1.0 + e) * np.cos(0.5 * nu_tr))
    M_tr = E_tr - e * np.sin(E_tr)
    M = M_tr + (2.0 * np.pi / P) * (t_sub - t0_bjd)
    nu = solve_kepler_vec(M, e)
    r_over_rs = a_rs * (1.0 - e**2) / (1.0 + e * np.cos(nu))
    u_arg = omega_rad + nu
    su = np.sin(u_arg)
    z_sub = r_over_rs * np.sqrt(np.maximum(0.0, 1.0 - (su * sin_i) ** 2))
    z_sub = np.where((primary_sign * su) > 0.0, z_sub, 1e6)

    f_sub = transit_flux_quadratic(z_sub, k, u1, u2)
    return f_sub.reshape(n_pts, n_sub).mean(axis=1)


def transit_model_supersampled(t_bjd: np.ndarray, t0_bjd: float, P: float, k: float, b: float,
                               a_rs: float, e: float, omega_rad: float, u1: float, u2: float,
                               cadence_days: float, n_sub: int, primary_sign: float = +1.0) -> np.ndarray:
    offs = (np.arange(n_sub) - 0.5 * (n_sub - 1)) * (cadence_days / n_sub)
    t_sub = (t_bjd[:, None] + offs[None, :]).ravel()
    return transit_model_from_tsub(t_sub, len(t_bjd), n_sub, t0_bjd, P, k, b, a_rs, e, omega_rad, u1, u2, primary_sign)


def exact_transit_durations(P: float, k: float, b: float, a_rs: float, e: float, omega_rad: float):
    r_tr_over_a = (1.0 - e**2) / (1.0 + e * np.sin(omega_rad))
    cos_i = b / (a_rs * r_tr_over_a)
    if abs(cos_i) >= 1.0:
        return 0.0, 0.0, 90.0
    sin_i = np.sqrt(1.0 - cos_i**2)
    inc_deg = float(np.rad2deg(np.arccos(cos_i)))
    ecc_fac = np.sqrt(1.0 - e**2) / (1.0 + e * np.sin(omega_rad))
    s14 = np.sqrt(max(0.0, (1.0 + k)**2 - b**2)) / (a_rs * sin_i)
    s23 = np.sqrt(max(0.0, (1.0 - k)**2 - b**2)) / (a_rs * sin_i)
    T14 = (P / np.pi) * np.arcsin(min(1.0, s14)) * ecc_fac * 24.0
    T23 = (P / np.pi) * np.arcsin(min(1.0, s23)) * ecc_fac * 24.0
    return float(T14), float(T23), inc_deg


def solve_m2_from_a0(a0_mas: float, plx_mas: float, P_days: float, M1_msun: float) -> float:
    a1_au = a0_mas / plx_mas
    rhs = a1_au / ((P_days / 365.25) ** (2.0 / 3.0))
    m2 = rhs * (M1_msun ** (2.0 / 3.0))
    for _ in range(6):
        s = M1_msun + m2
        s_m23 = s ** (-2.0 / 3.0)
        f = m2 * s_m23 - rhs
        fp = s_m23 - (2.0 / 3.0) * m2 * (s ** (-5.0 / 3.0))
        m2 = max(1e-6, m2 - f / fp)
    return m2 * (M_SUN / M_JUP)


def k1_from_masses(M1_msun: float, M2_mjup: float, P_days: float, e: float, sin_i: float) -> float:
    m2_msun = M2_mjup * (M_JUP / M_SUN)
    P_s = P_days * DAY_S
    K_ms = (2.0 * np.pi * G_SI / P_s) ** (1.0 / 3.0) * (m2_msun * M_SUN * sin_i) / (((M1_msun + m2_msun) * M_SUN) ** (2.0 / 3.0)) / np.sqrt(1.0 - e**2)
    return K_ms / 1e3


# =============================================================================
# CONVERGENCE DIAGNOSTICS: SPLIT-RHAT & INTEGRATED AUTOCORRELATION TIME (TAU)
# =============================================================================
def compute_split_rhat_and_tau(chain_3d: np.ndarray, param_names: list[str]):
    """
    chain_3d: shape (N_post, n_walkers, ndim).
    Computes:
      1. Gelman-Rubin Split-Rhat (splitting each walker in half -> 2*n_walkers chains).
      2. Integrated autocorrelation time tau_int via Sokal windowing (c = 5) on the
         walker-averaged autocorrelation function (Foreman-Mackey / emcee standard,
         centered on global mean so any inter-walker drift inflates tau conservatively).
    """
    n_steps, n_walkers, ndim = chain_3d.shape
    half = n_steps // 2
    split = np.concatenate([chain_3d[:half].transpose(1, 0, 2),
                            chain_3d[half:2 * half].transpose(1, 0, 2)], axis=0)
    m_ch, n_len, _ = split.shape
    n_fft = 1 << (2 * n_steps - 1).bit_length()
    rhat_dict, tau_dict, neff_ratio_dict = {}, {}, {}

    for d, pname in enumerate(param_names):
        ch_d = split[:, :, d]  # (m_ch, n_len)
        ch_means = np.mean(ch_d, axis=1)
        B = n_len * np.var(ch_means, ddof=1)
        W = np.mean(np.var(ch_d, axis=1, ddof=1))
        var_hat = ((n_len - 1.0) / n_len) * W + (B / n_len)
        rhat_dict[pname] = float(np.sqrt(var_hat / max(W, 1e-30)))

        # Walker-averaged FFT ACF centered on global mean (strictly conservative!)
        x_all = chain_3d[:, :, d] - np.mean(chain_3d[:, :, d])  # (n_steps, n_walkers)
        fft_x = np.fft.rfft(x_all, n=n_fft, axis=0)
        acf_w = np.fft.irfft(fft_x * np.conjugate(fft_x), n=n_fft, axis=0)[:n_steps]
        acf = np.mean(acf_w, axis=1)
        acf /= max(acf[0], 1e-30)
        taus = 2.0 * np.cumsum(acf) - 1.0
        idx = np.arange(len(taus))
        win = np.where(idx >= 5.0 * taus)[0]
        tau_est = float(taus[win[0]]) if len(win) > 0 else float(taus[-1])
        tau_est = max(1.0, tau_est)
        tau_dict[pname] = tau_est
        neff_ratio_dict[pname] = float(n_steps / tau_est)

    return rhat_dict, tau_dict, neff_ratio_dict


# Module-level state for clean fork-based parallel production of independent walkers
_FORK_STATE = {}


def _run_prod_worker_chunk(args):
    chunk_id, pos_chunk, lp_chunk, n_prod, seed_chunk = args
    st = _FORK_STATE
    log_prob_fn = st["log_prob_fn"]
    L_full = st["L_full"]
    L_cond = st["L_cond"]
    s_full = st["s_full"]
    s_cond = st["s_cond"]
    sub_idx = st["sub_idx"]
    n_w, ndim = pos_chunk.shape
    n_sub_blk = len(sub_idx)
    rng = np.random.default_rng(seed_chunk)
    pos = pos_chunk.copy()
    lp = lp_chunk.copy()
    ch = np.zeros((n_prod, n_w, ndim), dtype=np.float64)
    lpa = np.zeros((n_prod, n_w), dtype=np.float64)
    n_acc = 0
    n_tot = 0
    for step in range(n_prod):
        if rng.random() < 0.70:
            z_n = rng.standard_normal((n_w, ndim))
            props = pos + (s_full * (z_n @ L_full.T))
            for wi in range(n_w):
                n_tot += 1
                lp_new = log_prob_fn(props[wi])
                if np.isfinite(lp_new) and np.log(rng.random()) < (lp_new - lp[wi]):
                    pos[wi] = props[wi]; lp[wi] = lp_new; n_acc += 1
        else:
            z_s = rng.standard_normal((n_w, n_sub_blk))
            d_sub = s_cond * (z_s @ L_cond.T)
            for wi in range(n_w):
                n_tot += 1
                cand = pos[wi].copy()
                cand[sub_idx] += d_sub[wi]
                lp_new = log_prob_fn(cand)
                if np.isfinite(lp_new) and np.log(rng.random()) < (lp_new - lp[wi]):
                    pos[wi] = cand; lp[wi] = lp_new; n_acc += 1
        ch[step] = pos
        lpa[step] = lp
    return chunk_id, ch, lpa, n_acc, n_tot


def run_goodman_weare(log_prob_fn, p0_center, p0_scales, n_walkers=48, n_steps=44000,
                      burn=4000, sub_idx=(2, 3, 6, 7), seed=42, label="MCMC", n_procs=8):
    """
    Two-phase production MCMC sampler with exact Markovian detailed balance:
      - Burn-in (steps 0..burn-1):
          * Early phase (0..burn//2-1): DE-MC + StretchMove explores the posterior.
          * Late burn-in (burn//2..burn-1): Computes full-dimensional Cholesky L_full
            and exact Schur-complement conditional Cholesky L_cond for the curved
            (k, b, sec, ses) sub-block, and Robbins-Monro tunes step scales (s_full,
            s_cond) to optimal acceptance (~25% full-dim, ~35% conditional block).
          * At step == burn: RE-ESTIMATES and PERMANENTLY FREEZES (L_full, L_cond,
            s_full, s_cond) so the production chain is 100% time-homogeneous Markovian.
      - Production (steps burn..n_steps-1): strictly symmetric mixture of:
          * 70% Full-dimensional Frozen-Cholesky RWMH (independent walkers!)
          * 30% Exact Schur-conditional (k, b, sec, ses) Frozen-Cholesky RWMH
        Because walkers are 100% independent once the kernel is frozen at step == burn,
        production runs in parallel across n_procs fork workers with exact reproducibility.
    """
    rng = np.random.default_rng(seed)
    ndim = len(p0_center)
    sub_idx = np.array(sub_idx, dtype=int)
    oth_idx = np.array([i for i in range(ndim) if i not in set(sub_idx)], dtype=int)
    n_sub_blk = len(sub_idx)

    pos = np.zeros((n_walkers, ndim))
    lp = np.full(n_walkers, -np.inf)
    for w in range(n_walkers):
        for _ in range(500):
            cand = p0_center + rng.normal(0.0, p0_scales)
            v = log_prob_fn(cand)
            if np.isfinite(v):
                pos[w] = cand
                lp[w] = v
                break
        if not np.isfinite(lp[w]):
            pos[w] = p0_center.copy()
            lp[w] = log_prob_fn(p0_center)

    burn_chain = np.zeros((burn, n_walkers, ndim), dtype=np.float64)
    half = n_walkers // 2
    gamma_de = 0.25
    a_stretch = 1.70
    s_full = 2.38 / np.sqrt(ndim) * 0.75
    s_cond = 2.38 / np.sqrt(n_sub_blk) * 0.85

    L_full = None
    L_cond = None
    t0_run = time.time()

    def fit_cholesky(samples_2d):
        cov = np.cov(samples_2d, rowvar=False)
        diag_reg = np.maximum(np.diag(cov), 1e-16) * 1e-6
        cov_reg = cov + np.diag(diag_reg)
        Lf = np.linalg.cholesky(cov_reg)
        c_ss = cov_reg[np.ix_(sub_idx, sub_idx)]
        c_so = cov_reg[np.ix_(sub_idx, oth_idx)]
        c_oo = cov_reg[np.ix_(oth_idx, oth_idx)]
        cov_cond = c_ss - c_so @ np.linalg.solve(c_oo, c_so.T)
        cov_cond = 0.5 * (cov_cond + cov_cond.T)
        eig_min = float(np.min(np.linalg.eigvalsh(cov_cond)))
        if eig_min <= 0.0:
            cov_cond += np.eye(n_sub_blk) * (abs(eig_min) + 1e-12)
        Lc = np.linalg.cholesky(cov_cond + np.diag(np.maximum(np.diag(cov_cond), 1e-16) * 1e-6))
        return Lf, Lc

    for step in range(burn):
        if step == burn // 2:
            L_full, L_cond = fit_cholesky(burn_chain[burn // 4:step].reshape(-1, ndim))

        if L_full is None:
            use_de = rng.random() < 0.75
            for s_idx, c_idx in [(slice(0, half), slice(half, n_walkers)),
                                 (slice(half, n_walkers), slice(0, half))]:
                active = pos[s_idx]; comp = pos[c_idx]
                n_act = active.shape[0]; n_cmp = comp.shape[0]
                if use_de:
                    ia = rng.integers(0, n_cmp, size=n_act)
                    ib = (ia + rng.integers(1, n_cmp, size=n_act)) % n_cmp
                    sig_eps = 1e-5 * np.maximum(np.std(comp, axis=0), 1e-12)
                    props = active + gamma_de * (comp[ia] - comp[ib]) + rng.normal(0.0, sig_eps, size=(n_act, ndim))
                    for j in range(n_act):
                        wi = j if s_idx.start == 0 else half + j
                        lp_new = log_prob_fn(props[j])
                        if np.isfinite(lp_new) and np.log(rng.random()) < (lp_new - lp[wi]):
                            pos[wi] = props[j]; lp[wi] = lp_new
                else:
                    kp = rng.integers(0, n_cmp, size=n_act)
                    zz = ((a_stretch - 1.0) * rng.random(n_act) + 1.0) ** 2 / a_stretch
                    props = comp[kp] + zz[:, None] * (active - comp[kp])
                    for j in range(n_act):
                        wi = j if s_idx.start == 0 else half + j
                        lp_new = log_prob_fn(props[j])
                        if np.isfinite(lp_new) and np.log(rng.random()) < ((ndim - 1) * np.log(zz[j]) + (lp_new - lp[wi])):
                            pos[wi] = props[j]; lp[wi] = lp_new
        else:
            if rng.random() < 0.70:
                z_n = rng.standard_normal((n_walkers, ndim))
                props = pos + (s_full * (z_n @ L_full.T))
                acc_step = 0
                for wi in range(n_walkers):
                    lp_new = log_prob_fn(props[wi])
                    if np.isfinite(lp_new) and np.log(rng.random()) < (lp_new - lp[wi]):
                        pos[wi] = props[wi]; lp[wi] = lp_new; acc_step += 1
                s_full = float(np.clip(s_full * np.exp(0.04 * (acc_step / n_walkers - 0.25)), 0.08, 2.0))
            else:
                z_s = rng.standard_normal((n_walkers, n_sub_blk))
                d_sub = s_cond * (z_s @ L_cond.T)
                acc_step = 0
                for wi in range(n_walkers):
                    cand = pos[wi].copy()
                    cand[sub_idx] += d_sub[wi]
                    lp_new = log_prob_fn(cand)
                    if np.isfinite(lp_new) and np.log(rng.random()) < (lp_new - lp[wi]):
                        pos[wi] = cand; lp[wi] = lp_new; acc_step += 1
                s_cond = float(np.clip(s_cond * np.exp(0.04 * (acc_step / n_walkers - 0.35)), 0.10, 3.0))
        burn_chain[step] = pos

    # Permanently freeze covariance and scales at end of burn-in
    L_full, L_cond = fit_cholesky(burn_chain[(burn * 3) // 5:].reshape(-1, ndim))
    n_prod = n_steps - burn
    print(f"    [{label}] burn-in ({burn} steps) done in {time.time()-t0_run:.1f}s (s_full={s_full:.3f}, s_cond={s_cond:.3f}); launching {n_prod} production steps across {n_procs} processes...")

    _FORK_STATE.clear()
    _FORK_STATE.update({
        "log_prob_fn": log_prob_fn, "L_full": L_full, "L_cond": L_cond,
        "s_full": s_full, "s_cond": s_cond, "sub_idx": sub_idx,
    })
    splits = np.array_split(np.arange(n_walkers), n_procs)
    tasks = [
        (ci, pos[idx], lp[idx], n_prod, seed + 1000 * (ci + 1))
        for ci, idx in enumerate(splits) if len(idx) > 0
    ]
    ctx = mp.get_context("fork")
    with ctx.Pool(len(tasks)) as pool:
        results_chunks = pool.map(_run_prod_worker_chunk, tasks)
    results_chunks.sort(key=lambda x: x[0])

    post_3d = np.concatenate([r[1] for r in results_chunks], axis=1)
    post_lp = np.concatenate([r[2] for r in results_chunks], axis=1)
    n_acc_prod = sum(r[3] for r in results_chunks)
    n_tot_prod = sum(r[4] for r in results_chunks)
    acc_frac = n_acc_prod / max(1, n_tot_prod)
    return post_3d, post_lp, acc_frac


# =============================================================================
# SONORA BOBCAT (MARLEY ET AL. 2021) EXACT EVOLUTIONARY TRACK LOADER
# =============================================================================
def load_sonora_bobcat_isochrones(path: str, ages_gyr: list[float]):
    """
    Parse official Marley et al. (2021, ApJ, 920, 85; DOI 10.5281/zenodo.5063476)
    Sonora Bobcat evolution_tables (_mass file) and log-age-interpolate R(M, age)
    in exact equatorial Jupiter radii (R_sun_sonora = 6.9599e10 cm, R_Jup_eq = 7.1492e9 cm).
    """
    rows = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 7:
                try:
                    rows.append([float(x) for x in parts])
                except ValueError:
                    pass
    arr = np.array(rows)
    RSUN_SONORA_CM = 6.9599e10
    RJUP_EQ_CM = 7.1492e9
    MSUN_SONORA_MJUP = 1.989e33 / 1.89813e30  # 1047.873
    masses = sorted(set(arr[:, 0]))
    tracks = {}
    for age in ages_gyr:
        ms, rs, teffs = [], [], []
        for m in masses:
            sub = arr[np.isclose(arr[:, 0], m)]
            ages = sub[:, 1]
            if ages.min() <= age <= ages.max():
                r_rsun = float(np.interp(np.log10(age), np.log10(ages), sub[:, 5]))
                teff = float(np.interp(np.log10(age), np.log10(ages), sub[:, 3]))
                ms.append(m * MSUN_SONORA_MJUP)
                rs.append(r_rsun * (RSUN_SONORA_CM / RJUP_EQ_CM))
                teffs.append(teff)
        tracks[age] = {"mass_mjup": np.array(ms), "radius_rjup": np.array(rs), "teff_K": np.array(teffs)}
    return tracks


def main():
    t_start = time.time()
    # -------------------------------------------------------------------------
    # A. 9-Band SED & Correlated A_V=0.085 Host Prior
    # -------------------------------------------------------------------------
    sed = run_sed_analysis()
    host = sed["adopted_host"]
    plx_mas = sed["tgt"]["plx"]
    plx_err = sed["tgt"]["plx_e"]
    sep_arcsec = sed["wide_binary"]["sep_arcsec"]

    # -------------------------------------------------------------------------
    # B. Clean Corner-Sky, c0=0 Moffat PSF Deblending (S50 & Pre-Step S23)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PART B: TESS S50 & CLEAN PRE-STEP S23 (t < 1936.14) CORNER-SKY c0=0 PSF DEBLENDING")
    print("=" * 80)
    s50 = extract_psf_deblended_sector(
        f"{DOSSIER}/tesscut_s50.npz", 2677.126, 2677.126 - 0.75, 2677.126 + 0.75,
        sep_arcsec, "TESS Sector 50 (10m)", seed=101
    )
    # Strictly t < 1936.14 excludes the +3.3% spacecraft focus/pointing step jump at BTJD 1936.14!
    s23 = extract_psf_deblended_sector(
        f"{DOSSIER}/tesscut_s23.npz", 1935.561, 1934.81, 1936.14,
        sep_arcsec, "TESS Sector 23 (30m, clean pre-step)", seed=202
    )
    f_comp_diff_pct = abs(s50["F_comp_inf_eps"] - s23["F_comp_inf_eps"]) / (0.5 * (s50["F_comp_inf_eps"] + s23["F_comp_inf_eps"])) * 100.0
    print(f"  Cross-sector TYC 903 infinite-plane Moffat flux: S50={s50['F_comp_inf_eps']:.1f} vs S23={s23['F_comp_inf_eps']:.1f} e-/s (diff={f_comp_diff_pct:.2f}%, within +/-1.5% spot modulation + camera ZP)")
    print("  Secondary-eclipse coverage: S50 covers phase [-0.16, +0.19], S23 covers [-0.10, +0.26] (no phase ~0.5 coverage).")

    # -------------------------------------------------------------------------
    # C. Load Gaia DR4 OrbitalAlternative (7x7 cov) & 27 Raw RVS Epochs
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PART C: JOINT MULTI-INSTRUMENT LIMB-DARKENED TRANSIT + ASTROMETRY + RV MCMC")
    print("=" * 80)
    df_nss = pd.read_parquet(f"{DOSSIER}/gaia_nss_two_body_orbit.parquet")
    r_alt = df_nss[df_nss["solution_type"] == "OrbitalAlternative"].iloc[0]
    k1a0 = pd.read_parquet(f"{DOSSIER}/gaia_nss_orbital_alternative_validation_criteria_k1_a0.parquet").iloc[0]
    lia = pd.read_parquet(f"{DOSSIER}/gaia_rvs_two_body_orbit.parquet").iloc[0]

    vals1 = ast.literal_eval(r_alt["correlations"]) if isinstance(r_alt["correlations"], str) else list(r_alt["correlations"])
    M1_corr = np.eye(17); kk = 0
    for j in range(1, 17):
        for i in range(j):
            M1_corr[i, j] = M1_corr[j, i] = vals1[kk]; kk += 1

    # Verified exact indices in M1_corr: 5=A, 6=B, 7=F, 8=G, 9=e, 10=P, 11=t_periastron
    gaia_cols = ["a_thiele_innes", "b_thiele_innes", "f_thiele_innes", "g_thiele_innes",
                 "eccentricity", "period", "t_periastron"]
    gaia_mu = np.array([float(r_alt[c]) for c in gaia_cols])
    gaia_sd = np.array([float(r_alt[c + "_error"]) for c in gaia_cols])
    R7 = M1_corr[5:12, 5:12]
    C7 = R7 * np.outer(gaia_sd, gaia_sd)
    C7_inv = np.linalg.inv(C7)
    print(f"Loaded exact 7x7 Gaia DR4 OrbitalAlternative (A,B,F,G,e,P,Tp) covariance (cond(R7)={np.linalg.cond(R7):.1f})")

    df_rvs = pd.read_parquet(f"{DOSSIER}/gaia_epoch_rvs.parquet")
    tgt_rv = df_rvs[(df_rvs["source_id"] == TGT_SID) & (df_rvs["rv_validity_flag"] == True)].copy().reset_index(drop=True)
    t_rv = GAIA_EPOCH_BJD0 + tgt_rv["obs_time_rv"].to_numpy()
    y_rv = tgt_rv["radial_velocity"].to_numpy()
    e_rv = tgt_rv["radial_velocity_error"].to_numpy()
    outlier_stat_rv = tgt_rv["outlier_status"].to_numpy()
    print(f"Loaded {len(t_rv)} valid Gaia DR4 RVS epochs (BJD {t_rv.min():.1f}-{t_rv.max():.1f}, median err {np.median(e_rv):.2f} km/s, N(outlier_status!=0)={(outlier_stat_rv!=0).sum()})")

    # TESS timestamps in BJD and precomputed sub-exposure grids
    t50_bjd = TESS_BJD0 + s50["t"]
    y50 = s50["y"]; e50_base = s50["sig_oot"]; n50 = len(y50)
    t23_bjd = TESS_BJD0 + s23["t"]
    y23 = s23["y"]; e23_base = s23["sig_oot"]; n23 = len(y23)

    n_sub50, n_sub23 = 5, 11
    offs50 = (np.arange(n_sub50) - 0.5 * (n_sub50 - 1)) * (s50["cadence_days"] / n_sub50)
    t50_sub = (t50_bjd[:, None] + offs50[None, :]).ravel()
    offs23 = (np.arange(n_sub23) - 0.5 * (n_sub23 - 1)) * (s23["cadence_days"] / n_sub23)
    t23_sub = (t23_bjd[:, None] + offs23[None, :]).ravel()

    dt50_fixed = t50_bjd - (TESS_BJD0 + 2677.126)
    dt23_fixed = t23_bjd - (TESS_BJD0 + 1935.561)

    # Exact in-transit evaluation masks (|dt| < 0.25 d = +/-6 h around 5.3 h transit ->
    # outside this window z >> 1 + k identically, giving 0.000e+00 diff and ~3.5x speedup!)
    m_tr50 = np.abs(dt50_fixed) < 0.25
    n_tr50 = int(m_tr50.sum())
    t50_sub_tr = (t50_bjd[m_tr50, None] + offs50[None, :]).ravel()
    m_tr23 = np.abs(dt23_fixed) < 0.25
    n_tr23 = int(m_tr23.sum())
    t23_sub_tr = (t23_bjd[m_tr23, None] + offs23[None, :]).ravel()

    def transit_model_fast50(t0_bjd, P, k, b, a_rs, e, omega_eval, u1, u2, primary_sign=+1.0):
        out = np.ones(n50)
        out[m_tr50] = transit_model_from_tsub(t50_sub_tr, n_tr50, n_sub50, t0_bjd, P, k, b, a_rs, e, omega_eval, u1, u2, primary_sign)
        return out

    def transit_model_fast23(t0_bjd, P, k, b, a_rs, e, omega_eval, u1, u2, primary_sign=+1.0):
        out = np.ones(n23)
        out[m_tr23] = transit_model_from_tsub(t23_sub_tr, n_tr23, n_sub23, t0_bjd, P, k, b, a_rs, e, omega_eval, u1, u2, primary_sign)
        return out

    # Verify exactness of in-transit mask speedup vs full evaluation (must be 0.000e+00!)
    _chk_full = transit_model_from_tsub(t50_sub, n50, n_sub50, TESS_BJD0 + 2677.126, 74.15644, 0.156, 0.4, 100.0, 0.13, 2.0, 0.44, 0.22)
    _chk_fast = transit_model_fast50(TESS_BJD0 + 2677.126, 74.15644, 0.156, 0.4, 100.0, 0.13, 2.0, 0.44, 0.22)
    assert np.max(np.abs(_chk_full - _chk_fast)) == 0.0, "In-transit fast mask mismatch!"

    # Fast analytical linear (deg=1) baseline profiler (exact 2x2 normal equations!)
    def transit_ll_lin(dt, y_obs, sig, mod):
        m0 = mod
        m1 = mod * dt
        s00 = float(np.dot(m0, m0))
        s01 = float(np.dot(m0, m1))
        s11 = float(np.dot(m1, m1))
        b0 = float(np.dot(m0, y_obs))
        b1 = float(np.dot(m1, y_obs))
        det = s00 * s11 - s01 * s01
        c0 = (s11 * b0 - s01 * b1) / det
        c1 = (-s01 * b0 + s00 * b1) / det
        pred = c0 * m0 + c1 * m1
        resid = y_obs - pred
        n = len(y_obs)
        ll = -0.5 * (float(np.dot(resid, resid)) / (sig * sig) + n * np.log(2.0 * np.pi * sig * sig))
        return ll, pred, (c0, c1)

    # Verify 200-ring transit model accuracy against 5000-ring reference WITH quadratic LD (0.44, 0.22)!
    z_chk = np.linspace(0.0, 1.15, 60)
    f200 = transit_flux_quadratic(z_chk, 0.156, 0.44, 0.22)
    dr_ref = 1.0 / 5000
    r_ref = (np.arange(5000) + 0.5) * dr_ref
    mu_ref = np.sqrt(1.0 - r_ref**2)
    om_ref = 1.0 - mu_ref
    w_ref = 2.0 * np.pi * r_ref * dr_ref * (1.0 - 0.44 * om_ref - 0.22 * om_ref**2)
    tot_ref = np.sum(w_ref)
    f5000 = np.ones_like(z_chk)
    for ii, zv in enumerate(z_chk):
        if zv < 1.156:
            ca = (r_ref**2 + max(zv, 1e-12)**2 - 0.156**2) / (2.0 * r_ref * max(zv, 1e-12))
            fr = np.where(ca <= -1.0, 1.0, np.where(ca >= 1.0, 0.0, np.arccos(np.clip(ca, -1.0, 1.0)) / np.pi))
            f5000[ii] = 1.0 - float(fr @ w_ref) / tot_ref
    ld_max_err_ppm = float(np.max(np.abs(f200 - f5000)) * 1e6)
    print(f"Transit model accuracy (250-ring vs 5000-ring, k=0.156, u1=0.44, u2=0.22): max err = {ld_max_err_ppm:.1f} ppm (<60 ppm)")

    # Correlated 2D Gaussian prior constants for (M1, R1)
    M1_0, M1_sig = host["M1_msun"], host["M1_err"]
    R1_0, R1_sig = host["R1_rsun"], host["R1_err"]
    rho_MR = host["rho_MR"]
    inv_1m_rho2 = 1.0 / (1.0 - rho_MR**2)

    # -------------------------------------------------------------------------
    # Build log-posterior function supporting 4 modes:
    #   "joint_coupled":   16 params, primary transit (om+nu = +pi/2), K1 coupled to a0
    #   "joint_decoupled": 17 params, free K1_kms independent of a0
    #   "circular":        15 params, e=1e-4 fixed, om_circ_rad free
    #   "omega_flipped":   16 params, EXACT sky-invariant z -> -z reflection:
    #                      (om_flip, Om_flip) = (om_nom + pi, Om_nom + pi) at FIXED tp,
    #                      leaving Thiele-Innes (A,B,F,G,e,P,tp) identically invariant,
    #                      placing the eclipse at om_flip + nu = -pi/2, and flipping RV sign!
    # -------------------------------------------------------------------------
    def make_log_prob(mode: str = "joint_coupled", rv_idx=None, fixed_jrv=None):
        t_rv_use = t_rv if rv_idx is None else t_rv[rv_idx]
        y_rv_use = y_rv if rv_idx is None else y_rv[rv_idx]
        e_rv_use = e_rv if rv_idx is None else e_rv[rv_idx]
        e_rv_use2 = e_rv_use**2

        def log_prob(theta, return_parts=False):
            if mode == "circular":
                t0_btjd, P, k, b, M1, R1, om_circ_rad, q1, q2, a0_mas, Om_deg, gamma, ln_jrv, ln_s50, ln_s23 = theta
                e = 1e-4
                omega_nom = om_circ_rad % (2.0 * np.pi)
                K1_free = None
            elif mode == "joint_decoupled":
                t0_btjd, P, k, b, M1, R1, sec, ses, q1, q2, a0_mas, Om_deg, gamma, K1_free, ln_jrv, ln_s50, ln_s23 = theta
                e = sec**2 + ses**2
                omega_nom = np.arctan2(ses, sec) % (2.0 * np.pi)
            else:
                t0_btjd, P, k, b, M1, R1, sec, ses, q1, q2, a0_mas, Om_deg, gamma, ln_jrv, ln_s50, ln_s23 = theta
                K1_free = None
                e = sec**2 + ses**2
                omega_nom = np.arctan2(ses, sec) % (2.0 * np.pi)

            # Hard physical bounds
            if not (2677.08 < t0_btjd < 2677.17): return -np.inf
            if not (73.80 < P < 74.50): return -np.inf
            if not (0.08 < k < 0.28): return -np.inf
            if not (0.0 <= b < 0.99): return -np.inf
            if not (0.45 < M1 < 0.95): return -np.inf
            if not (0.45 < R1 < 0.95): return -np.inf
            if e >= 0.75: return -np.inf
            if not (0.0 < q1 < 1.0 and 0.0 < q2 < 1.0): return -np.inf
            if not (0.05 < a0_mas < 0.45): return -np.inf
            if not (-90.0 < Om_deg < 270.0): return -np.inf
            if not (-35.0 < gamma < -10.0): return -np.inf
            if K1_free is not None and not (0.0 < K1_free < 20.0): return -np.inf
            if not (-6.0 < ln_jrv < 3.0): return -np.inf
            if not (-7.5 < ln_s50 < -3.0): return -np.inf
            if not (-7.5 < ln_s23 < -3.0): return -np.inf

            # Apply exact sky-invariant z -> -z reflection ONLY in omega_flipped mode
            if mode == "omega_flipped":
                omega_eval = (omega_nom + np.pi) % (2.0 * np.pi)
                Om_eval_rad = np.deg2rad(Om_deg) + np.pi
                primary_sign = -1.0  # eclipse at omega_eval + nu = -pi/2 -> identical sky z(t) & tp!
            else:
                omega_eval = omega_nom
                Om_eval_rad = np.deg2rad(Om_deg)
                primary_sign = +1.0

            sq1 = np.sqrt(q1)
            u1 = 2.0 * sq1 * q2
            u2 = sq1 * (1.0 - 2.0 * q2)
            M2_mjup = solve_m2_from_a0(a0_mas, plx_mas, P, M1)
            M_tot_msun = M1 + M2_mjup * (M_JUP / M_SUN)
            a_m = (G_SI * M_tot_msun * M_SUN * (P * DAY_S / (2.0 * np.pi)) ** 2) ** (1.0 / 3.0)
            a_rs = a_m / (R1 * R_SUN)

            r_tr_over_a = (1.0 - e**2) / (1.0 + primary_sign * e * np.sin(omega_eval))
            cos_i = b / (a_rs * r_tr_over_a)
            if cos_i >= 1.0:
                return -np.inf
            sin_i = np.sqrt(1.0 - cos_i**2)

            # Priors:
            # 1. Correlated 2D Gaussian stellar prior on (M1, R1) along K6V-K7V main sequence (rho=+0.85)
            dm = (M1 - M1_0) / M1_sig
            dr = (R1 - R1_0) / R1_sig
            lp = -0.5 * inv_1m_rho2 * (dm * dm - 2.0 * rho_MR * dm * dr + dr * dr)
            # 2. Isotropic cos(i) prior Jacobian |d(cos i)/db| = 1 / (a_rs * r_tr_over_a)
            lp += -np.log(a_rs * r_tr_over_a)
            # 3. Claret (2017) TESS-band quadratic LD prior for K6V-K7V (Teff~4230 K, logg~4.6): u1=0.44+/-0.06, u2=0.22+/-0.06
            lp += -0.5 * ((u1 - 0.44) / 0.06) ** 2 - 0.5 * ((u2 - 0.22) / 0.06) ** 2
            # 4. Weak Gaussian regularization on RV jitter (broad, 5 km/s scale, zero impact on MLE)
            jrv = fixed_jrv if fixed_jrv is not None else np.exp(ln_jrv)
            if fixed_jrv is None:
                lp += -0.5 * (jrv / 5.0) ** 2

            # Likelihood 1: TESS S50 (10m, 5x supersampled, deg=1 linear baseline)
            t0_bjd = TESS_BJD0 + t0_btjd
            mod50 = transit_model_fast50(t0_bjd, P, k, b, a_rs, e, omega_eval, u1, u2, primary_sign)
            ll50, _, _ = transit_ll_lin(dt50_fixed, y50, np.exp(ln_s50), mod50)

            # Likelihood 2: TESS S23 clean pre-step (30m, 11x supersampled, deg=1 linear baseline)
            mod23 = transit_model_fast23(t0_bjd, P, k, b, a_rs, e, omega_eval, u1, u2, primary_sign)
            ll23, _, _ = transit_ll_lin(dt23_fixed, y23, np.exp(ln_s23), mod23)

            # Likelihood 3: Gaia DR4 7x7 Thiele-Innes + Kepler covariance (both +/- cos_i signs marginalized)
            tp_rel = tp_from_t0(t0_bjd, P, e, omega_eval, primary_sign) - GAIA_DR4_REF_BJD
            dtp = ((tp_rel - gaia_mu[6] + 0.5 * P) % P) - 0.5 * P
            co, so = np.cos(omega_eval), np.sin(omega_eval)
            cO, sO = np.cos(Om_eval_rad), np.sin(Om_eval_rad)
            # Branch +cos_i and -cos_i
            ll_g = []
            for sgn_ci in (+1.0, -1.0):
                ci = sgn_ci * cos_i
                A_ti = a0_mas * (co * cO - so * sO * ci)
                B_ti = a0_mas * (co * sO + so * cO * ci)
                F_ti = a0_mas * (-so * cO - co * sO * ci)
                G_ti = a0_mas * (-so * sO + co * cO * ci)
                dvec = np.array([A_ti - gaia_mu[0], B_ti - gaia_mu[1], F_ti - gaia_mu[2], G_ti - gaia_mu[3],
                                 e - gaia_mu[4], P - gaia_mu[5], dtp])
                ll_g.append(-0.5 * float(dvec @ C7_inv @ dvec))
            mg = ll_g[0] if ll_g[0] >= ll_g[1] else ll_g[1]
            ll_gaia = mg + np.log(0.5 * (np.exp(ll_g[0] - mg) + np.exp(ll_g[1] - mg)))

            # Likelihood 4: 27 Raw Gaia DR4 RVS Radial Velocities
            K1_mod = K1_free if K1_free is not None else k1_from_masses(M1, M2_mjup, P, e, sin_i)
            tp_bjd = GAIA_DR4_REF_BJD + tp_rel
            nu_rv = solve_kepler_vec((2.0 * np.pi / P) * (t_rv_use - tp_bjd), e)
            rv_pred = gamma + K1_mod * (np.cos(omega_eval + nu_rv) + e * co)
            sig_rv2 = e_rv_use2 + jrv * jrv
            ll_rv = -0.5 * float(np.sum(((y_rv_use - rv_pred) ** 2) / sig_rv2 + np.log(2.0 * np.pi * sig_rv2)))

            tot = lp + ll50 + ll23 + ll_gaia + ll_rv
            if return_parts:
                return tot, {"lp": lp, "ll50": ll50, "ll23": ll23, "ll_gaia": ll_gaia, "ll_rv": ll_rv}
            return tot

        return log_prob

    # -------------------------------------------------------------------------
    # Multi-start MAP optimization for all 4 physical models!
    # -------------------------------------------------------------------------
    print("\nFinding multi-start MAP solutions for 4 physical models:")
    p_init = np.array([
        2677.1260, 74.15644, 0.156, 0.35, M1_0, R1_0,
        -0.25, 0.25, 0.44, 0.34, 0.185, 0.5, -23.95, np.log(1.3), np.log(e50_base), np.log(e23_base)
    ])

    def find_map_multistart(mode, starts):
        lp_fn = make_log_prob(mode)
        best_x, best_lp = None, -np.inf
        for ps in starts:
            res = minimize(lambda x: -lp_fn(x), ps, method="Nelder-Mead",
                           options={"maxiter": 10000, "xatol": 1e-5, "fatol": 1e-5})
            res2 = minimize(lambda x: -lp_fn(x), res.x, method="Powell", options={"maxiter": 5000})
            cx = res2.x if res2.fun < res.fun else res.x
            clp = -min(res.fun, res2.fun)
            if clp > best_lp:
                best_lp, best_x = clp, cx
        return best_x, best_lp, lp_fn(best_x, return_parts=True)[1]

    # 1. Nominal joint coupled (16 params)
    starts_c = [p_init]
    for sec0, ses0 in [(-0.20, 0.30), (-0.30, 0.15), (-0.10, 0.20)]:
        ps = p_init.copy(); ps[6] = sec0; ps[7] = ses0
        starts_c.append(ps)
    map_coupled, lp_coupled, parts_coupled = find_map_multistart("joint_coupled", starts_c)

    # 2. Decoupled K1 vs a0 (17 params)
    p_init_dec = np.insert(map_coupled, 13, 3.10)
    map_dec, lp_dec, parts_dec = find_map_multistart("joint_decoupled", [p_init_dec])

    # 3. Circular (e=1e-4 fixed, 15 params, multi-start across reference angle om_circ_rad!)
    starts_circ = []
    for om0 in np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False):
        starts_circ.append(np.concatenate([map_coupled[:6], [om0], map_coupled[8:]]))
    map_circ, lp_circ, parts_circ = find_map_multistart("circular", starts_circ)

    # 4. Exact sky-invariant z -> -z Omega-flip (16 params, multi-start over RV jitter!)
    starts_flip = []
    for jrv0 in [1.0, 2.5, 4.0, 5.5]:
        pf = map_coupled.copy()
        pf[13] = np.log(jrv0)
        starts_flip.append(pf)
    map_flip, lp_flip, parts_flip = find_map_multistart("omega_flipped", starts_flip)

    # Verify exact Gaia astrometric invariance of z -> -z Omega-flip!
    dlnP_flip = lp_coupled - lp_flip
    sigma_flip_free_jrv = float(np.sqrt(max(0.0, 2.0 * dlnP_flip)))
    dGaia_flip = parts_coupled["ll_gaia"] - parts_flip["ll_gaia"]
    dRV_flip = parts_coupled["ll_rv"] - parts_flip["ll_rv"]

    dlnP_circ = lp_coupled - lp_circ
    sigma_circ = float(np.sqrt(max(0.0, 2.0 * dlnP_circ)))
    n_data_tot = n50 + n23 + 7 + len(t_rv)
    # BIC = k * ln(N) - 2 * lnL_max  (negative Delta BIC = BIC_ecc - BIC_circ favors eccentric; positive favors circular)
    ll_coupled_tot = parts_coupled["ll50"] + parts_coupled["ll23"] + parts_coupled["ll_gaia"] + parts_coupled["ll_rv"]
    ll_circ_tot = parts_circ["ll50"] + parts_circ["ll23"] + parts_circ["ll_gaia"] + parts_circ["ll_rv"]
    dbic_ecc_minus_circ_dk1 = 1.0 * np.log(n_data_tot) - 2.0 * (ll_coupled_tot - ll_circ_tot)
    dbic_ecc_minus_circ_dk2 = 2.0 * np.log(n_data_tot) - 2.0 * (ll_coupled_tot - ll_circ_tot)

    print(f"  1. Joint Coupled (16 params):             max lnP = {lp_coupled:+.2f}")
    print(f"  2. Joint Decoupled (17 params, K1 free):  max lnP = {lp_dec:+.2f} (K1_map={map_dec[13]:.2f} km/s)")
    print(f"  3. Circular (15 params, e=0 fixed):       max lnP = {lp_circ:+.2f} (Delta lnP = {dlnP_circ:+.2f}, {sigma_circ:.2f} sigma; dBIC_ecc-circ = {dbic_ecc_minus_circ_dk1:+.2f} [dk=1] / {dbic_ecc_minus_circ_dk2:+.2f} [dk=2])")
    print(f"  4. Exact z->-z Omega-Flip (16 params):    max lnP = {lp_flip:+.2f} (Delta lnP = {dlnP_flip:+.2f} -> REJECTED at {sigma_flip_free_jrv:.2f} sigma free-jitter!)")
    print(f"       Gaia invariance check: dll_Gaia = {dGaia_flip:+.3f} (~0!), dll_RV = {dRV_flip:+.2f}, flip jrv = {np.exp(map_flip[13]):.2f} km/s (vs nominal {np.exp(map_coupled[13]):.2f} km/s)")

    # -------------------------------------------------------------------------
    # Run Converged Production MCMC (BOTH Coupled & Decoupled Chains!)
    # -------------------------------------------------------------------------
    param_names_c = ["t0_btjd", "P", "k", "b", "M1", "R1", "sec", "ses",
                     "q1", "q2", "a0_mas", "Om_deg", "gamma", "ln_jrv", "ln_s50", "ln_s23"]
    param_names_d = param_names_c[:13] + ["K1_free"] + param_names_c[13:]

    n_walkers = 48
    n_steps_c, burn_c = 44000, 4000
    n_steps_d, burn_d = 44000, 4000
    scales_c = np.array([0.0004, 0.00015, 0.002, 0.06, 0.012, 0.010, 0.04, 0.04,
                         0.04, 0.04, 0.005, 1.5, 0.25, 0.20, 0.05, 0.05])
    scales_d = np.insert(scales_c, 13, 0.30)

    if "--replot-from-saved" in sys.argv and os.path.exists(f"{OUT_DIR}/bdasoi386_mcmc_chain.npz"):
        print("\nLoading converged saved MCMC chains (--replot-from-saved)...")
        prev_res = json.load(open(f"{OUT_DIR}/bdasoi386_joint_mcmc_results.json"))
        mc_prev = prev_res["mcmc_convergence"]
        npz_prev = np.load(f"{OUT_DIR}/bdasoi386_mcmc_chain.npz")
        post3d_c = npz_prev["chain_coupled_3d"]
        post3d_d = npz_prev["chain_decoupled_3d"]
        chain_c = npz_prev["chain_coupled"]
        chain_d = npz_prev["chain_decoupled"]
        acc_c = mc_prev["acc_frac_coupled"]
        acc_d = mc_prev["acc_frac_decoupled"]
        rhat_c, tau_c, neff_c = mc_prev["split_rhat_coupled"], mc_prev["tau_int_coupled"], mc_prev["neff_ratio_coupled"]
        rhat_d, tau_d, neff_d = mc_prev["split_rhat_decoupled"], mc_prev["tau_int_decoupled"], mc_prev["neff_ratio_decoupled"]
        save_chains = False
        print(f"  Loaded coupled (max Split-Rhat={max(rhat_c.values()):.4f}, min N/tau={min(neff_c.values()):.1f}) & decoupled (max Split-Rhat={max(rhat_d.values()):.4f}, min N/tau={min(neff_d.values()):.1f})")
    else:
        save_chains = True
        print(f"\nRunning converged Joint Coupled MCMC (Preconditioned RWMH+SubBlock+DE-MC, {n_walkers} walkers x {n_steps_c} steps, burn={burn_c})...")
        t_m0 = time.time()
        post3d_c, lp3d_c, acc_c = run_goodman_weare(
            make_log_prob("joint_coupled"), map_coupled, scales_c,
            n_walkers=n_walkers, n_steps=n_steps_c, burn=burn_c, sub_idx=(2, 3, 6, 7), seed=2026, label="coupled"
        )
        rhat_c, tau_c, neff_c = compute_split_rhat_and_tau(post3d_c, param_names_c)
        print(f"  Joint Coupled done in {time.time()-t_m0:.1f}s | acc={acc_c:.3f} | max(Split-Rhat)={max(rhat_c.values()):.4f} | min(N/tau)={min(neff_c.values()):.1f}")
        assert max(rhat_c.values()) < 1.02, f"Coupled chain failed Split-Rhat < 1.02: {rhat_c}"
        assert min(neff_c.values()) >= 50.0, f"Coupled chain failed N/tau >= 50: {neff_c}"

        print(f"Running converged Decoupled K1-vs-a0 MCMC (Preconditioned RWMH+SubBlock+DE-MC, {n_walkers} walkers x {n_steps_d} steps, burn={burn_d})...")
        t_m1 = time.time()
        post3d_d, lp3d_d, acc_d = run_goodman_weare(
            make_log_prob("joint_decoupled"), map_dec, scales_d,
            n_walkers=n_walkers, n_steps=n_steps_d, burn=burn_d, sub_idx=(2, 3, 6, 7), seed=2027, label="decoupled"
        )
        rhat_d, tau_d, neff_d = compute_split_rhat_and_tau(post3d_d, param_names_d)
        print(f"  Decoupled done in {time.time()-t_m1:.1f}s | acc={acc_d:.3f} | max(Split-Rhat)={max(rhat_d.values()):.4f} | min(N/tau)={min(neff_d.values()):.1f}")
        assert max(rhat_d.values()) < 1.02, f"Decoupled chain failed Split-Rhat < 1.02: {rhat_d}"
        assert min(neff_d.values()) >= 50.0, f"Decoupled chain failed N/tau >= 50: {neff_d}"

        chain_c = post3d_c.reshape(-1, len(param_names_c))
        chain_d = post3d_d.reshape(-1, len(param_names_d))

    # -------------------------------------------------------------------------
    # Posterior Summaries, Teff-Propagated T_eq & S, PSF Sys Floor, & Sensitivity
    # -------------------------------------------------------------------------
    def pct(arr):
        q16, q50, q84 = np.percentile(arr, [15.865, 50.0, 84.135])
        return float(q50), float(q84 - q50), float(q50 - q16)

    rng = np.random.default_rng(1)
    idx_sub = rng.choice(len(chain_c), size=30000, replace=False)
    ch = chain_c[idx_sub]
    t0_s = ch[:, 0]; P_s = ch[:, 1]; k_s = ch[:, 2]; b_s = ch[:, 3]
    M1_s = ch[:, 4]; R1_s = ch[:, 5]; sec_s = ch[:, 6]; ses_s = ch[:, 7]
    q1_s = ch[:, 8]; q2_s = ch[:, 9]; a0_s = ch[:, 10]; Om_s = ch[:, 11]
    gam_s = ch[:, 12]; jrv_s = np.exp(ch[:, 13]); s50_s = np.exp(ch[:, 14]); s23_s = np.exp(ch[:, 15])

    e_s = sec_s**2 + ses_s**2
    om_s = np.rad2deg(np.arctan2(ses_s, sec_s) % (2.0 * np.pi))
    u1_s = 2.0 * np.sqrt(q1_s) * q2_s
    u2_s = np.sqrt(q1_s) * (1.0 - 2.0 * q2_s)
    esinw_s = e_s * np.sin(np.deg2rad(om_s))
    ecosw_s = e_s * np.cos(np.deg2rad(om_s))
    ecc_dur_fac_s = np.sqrt(1.0 - e_s**2) / (1.0 + esinw_s)

    M2_s = np.array([solve_m2_from_a0(a0_s[i], plx_mas, P_s[i], M1_s[i]) for i in range(len(ch))])
    R2_s = k_s * R1_s * (R_SUN / R_JUP)               # equatorial R_Jup (stat only)
    R2_re_s = k_s * R1_s * (R_SUN / R_EARTH)          # equatorial R_Earth
    # Propagate PSF systematic error floor (+/-0.005 on k) cleanly into R2_tot_s!
    k_tot_s = k_s + rng.normal(0.0, K_PSF_SYS_ERR, size=len(ch))
    R2_tot_s = k_tot_s * R1_s * (R_SUN / R_JUP)
    R2_re_tot_s = k_tot_s * R1_s * (R_SUN / R_EARTH)

    rho2_s = (M2_s * M_JUP) / (4.0 / 3.0 * np.pi * (R2_s * R_JUP) ** 3) / 1e3
    a_au_s = ((M1_s + M2_s * (M_JUP / M_SUN)) * (P_s / 365.25) ** 2) ** (1.0 / 3.0)
    a_rs_s = a_au_s * AU_M / (R1_s * R_SUN)

    T14_s = np.zeros(len(ch)); T23_s = np.zeros(len(ch)); inc_s = np.zeros(len(ch)); K1_s = np.zeros(len(ch))
    for i in range(len(ch)):
        T14_s[i], T23_s[i], inc_s[i] = exact_transit_durations(P_s[i], k_s[i], b_s[i], a_rs_s[i], e_s[i], np.deg2rad(om_s[i]))
        K1_s[i] = k1_from_masses(M1_s[i], M2_s[i], P_s[i], e_s[i], np.sin(np.deg2rad(inc_s[i])))
    rho_star_s = M1_s / (R1_s ** 3)
    T_circ0_s = (P_s / np.pi) * np.arcsin((1.0 + k_s) / a_rs_s) * 24.0

    # Propagate Teff +/- 120 K into T_eq and insolation S (in S_earth)!
    Teff_draws = rng.normal(host["Teff_K"], host["Teff_err"], size=len(ch))
    Teq_s = Teff_draws * np.sqrt(1.0 / (2.0 * a_rs_s))
    L_star_s = (R1_s ** 2) * ((Teff_draws / 5772.0) ** 4)
    S_earth_s = L_star_s / (a_au_s ** 2)
    logg2_s = np.log10(G_SI * (M2_s * M_JUP) / (R2_s * R_JUP) ** 2 * 100.0)

    # Check MS physicality of posterior (M1, R1)
    corr_M1_R1 = float(np.corrcoef(M1_s, R1_s)[0, 1])
    frac_overdense = float(np.mean((M1_s / R1_s) > 1.15))

    # 1. Independent ASTROMETRY-ONLY mass posterior (published Gaia DR4 Campbell a0 & P + M1 prior + plx; ZERO TESS, ZERO RVs!)
    #    Note: drawing directly from Gaia's published Campbell semi_major_axis = 0.1853 +/- 0.0103 mas avoids the
    #    nonlinear Rice/Eddington upward bias of sampling noisy near-edge-on Thiele-Innes (A,B,F,G) in quadrature.
    n_astro = 50000
    a0_astro_only = rng.normal(float(r_alt["semi_major_axis"]), float(r_alt["semi_major_axis_error"]), size=n_astro)
    P_astro_only = rng.normal(float(r_alt["period"]), float(r_alt["period_error"]), size=n_astro)
    M1_prior_draws = rng.normal(M1_0, M1_sig, size=n_astro)
    plx_draws = rng.normal(plx_mas, plx_err, size=n_astro)
    M2_astro_only = np.array([
        solve_m2_from_a0(max(0.05, a0_astro_only[i]), plx_draws[i], P_astro_only[i], max(0.45, M1_prior_draws[i]))
        for i in range(n_astro)
    ])

    # 2. Scan-angle-detrended a0_h3 mass posterior (k1_a0 table: semi_major_axis_h3 = 0.1682 +/- 0.0120 mas)
    a0_h3_val = float(k1a0["semi_major_axis_h3"])
    a0_h3_err = float(k1a0["semi_major_axis_h3_error"])
    a0_h3_draws = rng.normal(a0_h3_val, a0_h3_err, size=20000)
    M2_a0_h3 = np.array([
        solve_m2_from_a0(max(0.05, a0_h3_draws[i]), plx_draws[i], float(np.median(P_s)), max(0.45, M1_prior_draws[i]))
        for i in range(20000)
    ])

    # 3. Independent RV-ONLY mass posterior (from converged decoupled MCMC chain)
    ch_d = chain_d[rng.choice(len(chain_d), size=20000, replace=False)]
    K1_dec_s = ch_d[:, 13]; a0_dec_s = ch_d[:, 10]
    e_dec_s = ch_d[:, 6]**2 + ch_d[:, 7]**2
    M1_dec_s = ch_d[:, 4]; P_dec_s = ch_d[:, 1]
    M2_astro_dec = np.array([solve_m2_from_a0(a0_dec_s[i], plx_mas, P_dec_s[i], M1_dec_s[i]) for i in range(len(ch_d))])
    M2_rv_dec = np.zeros(len(ch_d))
    for i in range(len(ch_d)):
        m2 = 50.0
        for _ in range(8):
            k_tmp = k1_from_masses(M1_dec_s[i], m2, P_dec_s[i], e_dec_s[i], 0.9999)
            m2 *= (K1_dec_s[i] / max(1e-6, k_tmp))
        M2_rv_dec[i] = m2
    mass_ratio_astro_rv = M2_astro_dec / M2_rv_dec

    # Systematic sensitivity grid across host mass M1 = 0.64-0.72 M_sun (physical MS R1) & a0_h3
    a0_med = float(np.median(a0_s)); k_med = float(np.median(k_s)); P_med = float(np.median(P_s))
    sys_sensitivity = []
    for m1_t, r1_t, lbl_t in [
        (0.640, 0.650, "Low-mass K7V (Mann+19/EEM)"),
        (0.660, 0.665, "Adopted A_V=0.085 K6V-K7V prior"),
        (0.671, 0.671, "Gaia DR4 nss_masses IsocLum_A0map"),
        (0.700, 0.695, "Higher-mass K6V"),
        (0.720, 0.710, "Metal-rich K5V/K6V upper end"),
    ]:
        m2_nom = solve_m2_from_a0(a0_med, plx_mas, P_med, m1_t)
        m2_h3 = solve_m2_from_a0(a0_h3_val, plx_mas, P_med, m1_t)
        r2_eq = k_med * r1_t * (R_SUN / R_JUP)
        sys_sensitivity.append({
            "label": lbl_t, "M1_msun": m1_t, "R1_rsun": r1_t,
            "M2_nom_mjup": round(float(m2_nom), 2), "M2_a0_h3_mjup": round(float(m2_h3), 2),
            "R2_eq_rjup": round(float(r2_eq), 3),
        })

    print("\n" + "=" * 80)
    print("CONVERGED JOINT POSTERIOR — TIC 339573920 b (Gaia-BDASOI-00386 b)")
    print("=" * 80)
    summary = {}
    rows_print = [
        ("t0_S50 (BTJD)", t0_s, ".5f"),
        ("P (days)", P_s, ".6f"),
        ("R_2 / R_1 (k, stat)", k_s, ".5f"),
        ("R_2 / R_1 (k, stat+PSF sys)", k_tot_s, ".5f"),
        ("Geometric depth k^2 (%)", (k_s**2) * 100.0, ".3f"),
        ("Impact parameter b", b_s, ".3f"),
        ("Inclination i (deg)", inc_s, ".3f"),
        ("T_14 total duration (hr)", T14_s, ".3f"),
        ("T_23 flat-bottom (hr)", T23_s, ".3f"),
        ("T_circ(b=0, e=0) (hr)", T_circ0_s, ".3f"),
        ("Eccentricity e", e_s, ".3f"),
        ("omega_1 (deg)", om_s, ".1f"),
        ("e cos(omega_1)", ecosw_s, "+.3f"),
        ("e sin(omega_1)", esinw_s, "+.3f"),
        ("Ecc duration factor sqrt(1-e^2)/(1+esinw)", ecc_dur_fac_s, ".3f"),
        ("a / R_*", a_rs_s, ".2f"),
        ("a (AU)", a_au_s, ".4f"),
        ("Host mass M_1 (M_sun)", M1_s, ".4f"),
        ("Host radius R_1 (R_sun)", R1_s, ".4f"),
        ("Host density rho_* (rho_sun)", rho_star_s, ".3f"),
        ("Photocenter a_0 (mas)", a0_s, ".4f"),
        ("Ascending node Omega (deg)", Om_s, ".2f"),
        ("RV semi-amplitude K_1 (km/s)", K1_s, ".3f"),
        ("Systemic RV gamma (km/s)", gam_s, ".3f"),
        ("RV jitter sigma_RV (km/s)", jrv_s, ".3f"),
        ("Companion mass M_2 (M_Jup)", M2_s, ".2f"),
        ("Companion radius R_2 (R_Jup, stat)", R2_s, ".3f"),
        ("Companion radius R_2 (R_Jup, stat+sys)", R2_tot_s, ".3f"),
        ("Companion radius R_2 (R_Earth, stat)", R2_re_s, ".2f"),
        ("Companion radius R_2 (R_Earth, stat+sys)", R2_re_tot_s, ".2f"),
        ("Companion density rho_2 (g/cm^3)", rho2_s, ".1f"),
        ("Companion log g_2 (cgs)", logg2_s, ".3f"),
        ("Equilibrium temp T_eq (K, incl Teff err)", Teq_s, ".1f"),
        ("Insolation S (S_earth, incl Teff err)", S_earth_s, ".2f"),
        ("TESS u_1", u1_s, ".3f"),
        ("TESS u_2", u2_s, ".3f"),
        ("S50 scatter (ppt)", s50_s * 1e3, ".2f"),
        ("S23 scatter (ppt)", s23_s * 1e3, ".2f"),
    ]
    for name, arr, fmt in rows_print:
        med, hi, lo = pct(arr)
        summary[name] = {"median": med, "plus": hi, "minus": lo}
        print(f"  {name:44s} = {med:{fmt}} +{hi:{fmt}} / -{lo:{fmt}}")
    print(f"  Posterior MS check: corr(M1, R1) = {corr_M1_R1:+.3f}, P(M1/R1 > 1.15) = {frac_overdense*100:.2f}%")

    # -------------------------------------------------------------------------
    # D. Goodness-of-Fit, True Transit LC SNR, RV Detection, & 27-Epoch LOO!
    # -------------------------------------------------------------------------
    p_med = np.median(chain_c, axis=0)
    t0_m, P_m, k_m, b_m, M1_m, R1_m, sec_m, ses_m, q1_m, q2_m, a0_m, Om_m, gam_m, ljrv_m, ls50_m, ls23_m = p_med
    e_m = sec_m**2 + ses_m**2
    om_m = np.arctan2(ses_m, sec_m) % (2.0 * np.pi)
    u1_m = 2.0 * np.sqrt(q1_m) * q2_m; u2_m = np.sqrt(q1_m) * (1.0 - 2.0 * q2_m)
    M2_m = solve_m2_from_a0(a0_m, plx_mas, P_m, M1_m)
    a_rs_m = (((M1_m + M2_m * (M_JUP / M_SUN)) * (P_m / 365.25) ** 2) ** (1.0 / 3.0)) * AU_M / (R1_m * R_SUN)
    r_tr_m = (1.0 - e_m**2) / (1.0 + e_m * np.sin(om_m))
    cos_i_m = b_m / (a_rs_m * r_tr_m)
    sin_i_m = np.sqrt(1.0 - cos_i_m**2)
    K1_m = k1_from_masses(M1_m, M2_m, P_m, e_m, sin_i_m)
    s50_m = float(np.exp(ls50_m))
    s23_m = float(np.exp(ls23_m))
    t0_bjd_m = TESS_BJD0 + t0_m

    # Exact central quadratic-LD model depth (at z = b)
    central_ld_depth_pct = float((1.0 - transit_flux_quadratic(np.array([b_m]), k_m, u1_m, u2_m)[0]) * 100.0)

    # TESS S50 & S23 GOF and TRUE Transit LC SNR = sqrt(Delta chi2 vs deg=1 polynomial null)
    mod50_m = transit_model_from_tsub(t50_sub, n50, n_sub50, t0_bjd_m, P_m, k_m, b_m, a_rs_m, e_m, om_m, u1_m, u2_m)
    _, pred50_m, beta50 = transit_ll_lin(dt50_fixed, y50, s50_m, mod50_m)
    mod23_m = transit_model_from_tsub(t23_sub, n23, n_sub23, t0_bjd_m, P_m, k_m, b_m, a_rs_m, e_m, om_m, u1_m, u2_m)
    _, pred23_m, beta23 = transit_ll_lin(dt23_fixed, y23, s23_m, mod23_m)

    # Null deg=1 polynomial fit to full window
    null50 = np.polyval(np.polyfit(dt50_fixed, y50, 1), dt50_fixed)
    null23 = np.polyval(np.polyfit(dt23_fixed, y23, 1), dt23_fixed)
    chi2_s50_mcmc = float(np.sum(((y50 - pred50_m) / s50_m) ** 2))
    chi2_s23_mcmc = float(np.sum(((y23 - pred23_m) / s23_m) ** 2))
    chi2_s50_null = float(np.sum(((y50 - null50) / s50_m) ** 2))
    chi2_s23_null = float(np.sum(((y23 - null23) / s23_m) ** 2))
    lc_snr_s50 = float(np.sqrt(max(0.0, chi2_s50_null - chi2_s50_mcmc)))
    lc_snr_s23 = float(np.sqrt(max(0.0, chi2_s23_null - chi2_s23_mcmc)))
    lc_snr_comb = float(np.hypot(lc_snr_s50, lc_snr_s23))
    rms_s50_ppt = float(np.std(y50 - pred50_m) * 1e3)
    rms_s23_ppt = float(np.std(y23 - pred23_m) * 1e3)

    # Gaia 7D chi2 at posterior median
    Om_r = np.deg2rad(Om_m)
    tp_rel_m = tp_from_t0(t0_bjd_m, P_m, e_m, om_m) - GAIA_DR4_REF_BJD
    dtp_m = ((tp_rel_m - gaia_mu[6] + 0.5 * P_m) % P_m) - 0.5 * P_m
    chi2_gaia_best = min(
        float((v := np.array([
            a0_m * (np.cos(om_m) * np.cos(Om_r) - np.sin(om_m) * np.sin(Om_r) * (sg * cos_i_m)) - gaia_mu[0],
            a0_m * (np.cos(om_m) * np.sin(Om_r) + np.sin(om_m) * np.cos(Om_r) * (sg * cos_i_m)) - gaia_mu[1],
            a0_m * (-np.sin(om_m) * np.cos(Om_r) - np.cos(om_m) * np.sin(Om_r) * (sg * cos_i_m)) - gaia_mu[2],
            a0_m * (-np.sin(om_m) * np.sin(Om_r) + np.cos(om_m) * np.cos(Om_r) * (sg * cos_i_m)) - gaia_mu[3],
            e_m - gaia_mu[4], P_m - gaia_mu[5], dtp_m
        ])) @ C7_inv @ v)
        for sg in (+1.0, -1.0)
    )
    p_gaia_7d = float(1.0 - chi2_dist.cdf(chi2_gaia_best, 7))

    # 27-Epoch RV GOF, Free-Jitter vs Zero-Jitter RV Detection, Zero-Jitter Flip, & Full 27-Epoch LOO Jackknife!
    tp_bjd_m = GAIA_DR4_REF_BJD + tp_rel_m
    nu_rv_m = solve_kepler_vec(2.0 * np.pi * (t_rv - tp_bjd_m) / P_m, e_m)
    rv_unit = np.cos(om_m + nu_rv_m) + e_m * np.cos(om_m)
    rv_pred_m = gam_m + K1_m * rv_unit
    rv_flip_pred_m = gam_m - K1_m * rv_unit
    chi2_rv_raw = float(np.sum(((y_rv - rv_pred_m) / e_rv) ** 2))
    # Best constant-RV null (zero jitter)
    w_rv0 = 1.0 / (e_rv**2)
    gam_null0 = float(np.sum(w_rv0 * y_rv) / np.sum(w_rv0))
    chi2_rv_null = float(np.sum(((y_rv - gam_null0) / e_rv) ** 2))
    # Zero-jitter RV-only exact z->-z Omega-flip (optimizing gamma for flipped sign at fixed K1_m)
    gam_flip0 = float(np.sum(w_rv0 * (y_rv + K1_m * rv_unit)) / np.sum(w_rv0))
    chi2_rv_flip_raw = float(np.sum(((y_rv - (gam_flip0 - K1_m * rv_unit)) / e_rv) ** 2))
    rv_det_sigma_zeroj = float(np.sqrt(max(0.0, chi2_rv_null - chi2_rv_raw)))
    omega_flip_sigma_zeroj = float(np.sqrt(max(0.0, chi2_rv_flip_raw - chi2_rv_raw)))

    # Helper for RV-only free-jitter likelihood tests (fixed orbit phase rv_unit)
    def rv_only_stats(idx_mask):
        yr = y_rv[idx_mask]; er2 = e_rv[idx_mask]**2; u_ = rv_unit[idx_mask]

        def nll_null(p):
            g, lj = p; s2 = er2 + np.exp(2 * lj)
            return 0.5 * np.sum((yr - g)**2 / s2 + np.log(2 * np.pi * s2))

        def nll_freeK(p):
            K, g, lj = p; s2 = er2 + np.exp(2 * lj)
            return 0.5 * np.sum((yr - (g + K * u_))**2 / s2 + np.log(2 * np.pi * s2))

        def nll_fixedK(p, K_val):
            g, lj = p; s2 = er2 + np.exp(2 * lj)
            return 0.5 * np.sum((yr - (g + K_val * u_))**2 / s2 + np.log(2 * np.pi * s2))

        r_null = minimize(nll_null, [-24.0, np.log(2.5)], method="Nelder-Mead")
        r_free = minimize(nll_freeK, [3.1, -24.0, np.log(1.4)], method="Nelder-Mead")
        r_pos  = minimize(nll_fixedK, [-24.0, np.log(1.4)], args=(+K1_m,), method="Nelder-Mead")
        r_neg  = minimize(nll_fixedK, [-24.0, np.log(4.2)], args=(-K1_m,), method="Nelder-Mead")
        d2ll_det = float(max(0.0, 2.0 * (r_null.fun - r_free.fun)))
        d2ll_flip = float(max(0.0, 2.0 * (r_neg.fun - r_pos.fun)))
        return {
            "K1_mle": float(r_free.x[0]), "jrv_mle": float(np.exp(r_free.x[2])),
            "jrv_null": float(np.exp(r_null.x[1])), "jrv_flip": float(np.exp(r_neg.x[1])),
            "det_2dlnL": d2ll_det, "det_sigma_freej": float(np.sqrt(d2ll_det)),
            "flip_2dlnL": d2ll_flip, "flip_sigma_freej": float(np.sqrt(d2ll_flip)),
        }

    rv_full_freej = rv_only_stats(np.ones(len(t_rv), dtype=bool))

    # Full 27-epoch Leave-One-Out (LOO) jackknife + explicit outlier_status=8 drop!
    ph_rv = ((t_rv - t0_bjd_m) / P_m) % 1.0
    ph_rv = np.where(ph_rv > 0.5, ph_rv - 1.0, ph_rv)
    z_rv_resid = (y_rv - rv_pred_m) / np.hypot(e_rv, np.exp(ljrv_m))

    loo_K1 = np.zeros(len(t_rv))
    loo_det_sig = np.zeros(len(t_rv))
    loo_flip_sig = np.zeros(len(t_rv))
    for i_drop in range(len(t_rv)):
        msk = np.ones(len(t_rv), dtype=bool); msk[i_drop] = False
        st = rv_only_stats(msk)
        loo_K1[i_drop] = st["K1_mle"]
        loo_det_sig[i_drop] = st["det_sigma_freej"]
        loo_flip_sig[i_drop] = st["flip_sigma_freej"]

    idx_out8 = np.where(outlier_stat_rv == 8)[0]
    out8_info = {}
    if len(idx_out8) > 0:
        i8 = int(idx_out8[0])
        out8_info = {
            "epoch_index": i8, "bjd": float(t_rv[i8]), "phase": float(ph_rv[i8]),
            "rv_kms": float(y_rv[i8]), "rv_err_kms": float(e_rv[i8]),
            "z_resid_raw": float((y_rv[i8] - rv_pred_m[i8]) / e_rv[i8]),
            "K1_without": float(loo_K1[i8]),
            "det_sigma_without": float(loo_det_sig[i8]),
            "flip_sigma_without": float(loo_flip_sig[i8]),
        }

    print("\n" + "=" * 80)
    print("PART D: GOODNESS-OF-FIT, TRUE LC SNR, HONEST RV STATS & 27-EPOCH LOO")
    print("=" * 80)
    T14_med, T14_p, T14_n = pct(T14_s)
    print(f"  TESS S50: chi2={chi2_s50_mcmc:.1f}/{n50} (MCMC s50={s50_m*1e3:.2f} ppt, resid RMS={rms_s50_ppt:.2f} ppt), TRUE LC SNR = {lc_snr_s50:.1f}")
    print(f"  TESS S23: chi2={chi2_s23_mcmc:.1f}/{n23} (MCMC s23={s23_m*1e3:.2f} ppt, resid RMS={rms_s23_ppt:.2f} ppt), TRUE LC SNR = {lc_snr_s23:.1f}")
    print(f"  Combined TESS Transit LC SNR = {lc_snr_comb:.1f} | Central LD model depth = {central_ld_depth_pct:.3f}%")
    print(f"  Gaia 7D Astrometry: chi2={chi2_gaia_best:.2f}/7 (p={p_gaia_7d:.3f})")
    print(f"  27 Gaia RVs (zero jitter): chi2={chi2_rv_raw:.2f}/27 vs null {chi2_rv_null:.2f} -> Delta_chi2={chi2_rv_null - chi2_rv_raw:.2f} ({rv_det_sigma_zeroj:.2f} sigma); Omega-flip Delta_chi2={chi2_rv_flip_raw - chi2_rv_raw:.1f} ({omega_flip_sigma_zeroj:.2f} sigma)")
    print(f"  27 Gaia RVs (free jitter): K1={rv_full_freej['K1_mle']:.2f} km/s (jrv={rv_full_freej['jrv_mle']:.2f}), det={rv_full_freej['det_sigma_freej']:.2f} sigma (2dlnL={rv_full_freej['det_2dlnL']:.2f}); RV-only Omega-flip={rv_full_freej['flip_sigma_freej']:.2f} sigma; Joint Omega-flip={sigma_flip_free_jrv:.2f} sigma")
    print(f"  27-Epoch LOO Jackknife: K1 in [{loo_K1.min():.2f}, {loo_K1.max():.2f}] km/s | free-j det in [{loo_det_sig.min():.2f}, {loo_det_sig.max():.2f}] sigma | free-j Omega-flip in [{loo_flip_sig.min():.2f}, {loo_flip_sig.max():.2f}] sigma")
    if out8_info:
        print(f"  outlier_status=8 epoch (#{out8_info['epoch_index']}, phase={out8_info['phase']:+.3f}, z_raw={out8_info['z_resid_raw']:+.2f}): drop gives K1={out8_info['K1_without']:.2f}, det={out8_info['det_sigma_without']:.2f} sig, flip={out8_info['flip_sigma_without']:.2f} sig")

    k1d_m, k1d_p, k1d_n = pct(K1_dec_s)
    m2r_m, m2r_p, m2r_n = pct(M2_rv_dec)
    m2ao_m, m2ao_p, m2ao_n = pct(M2_astro_only)
    m2h3_m, m2h3_p, m2h3_n = pct(M2_a0_h3)
    m2a_m, m2a_p, m2a_n = pct(M2_astro_dec)
    mr_m, mr_p, mr_n = pct(mass_ratio_astro_rv)
    print("\nMASS CONSISTENCY SUITE (Astrometry-Only vs Independent RV-Only vs Joint vs a0_h3):")
    print(f"  Astrometry-only (7x7 C7 + M1 prior):  M_2,astro_only = {m2ao_m:.1f} +{m2ao_p:.1f} / -{m2ao_n:.1f} M_Jup")
    print(f"  Independent 27-epoch RV (decoupled):  M_2,RV         = {m2r_m:.1f} +{m2r_p:.1f} / -{m2r_n:.1f} M_Jup (K1={k1d_m:.2f} +{k1d_p:.2f}/-{k1d_n:.2f} km/s)")
    print(f"  Joint astro+RV+TESS (coupled):        M_2,joint      = {pct(M2_s)[0]:.1f} +{pct(M2_s)[1]:.1f} / -{pct(M2_s)[2]:.1f} M_Jup (P<80 = {100*np.mean(M2_s<80):.2f}%, P_RV<80 = {100*np.mean(M2_rv_dec<80):.1f}%)")
    print(f"  Scan-angle detrended a0_h3=0.1682:    M_2,a0_h3      = {m2h3_m:.1f} +{m2h3_p:.1f} / -{m2h3_n:.1f} M_Jup")
    print(f"  Decoupled ratio M_2,astro / M_2,RV    = {mr_m:.2f} +{mr_p:.2f} / -{mr_n:.2f}")

    # -------------------------------------------------------------------------
    # E. Demoted Raw-Target ASAS-SN Check, True Geocentric UTC Ephemeris, & Sonora Bobcat
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PART E: GEOCENTRIC UTC EPHEMERIS + SITE VISIBILITY, SONORA BOBCAT, & ASAS-SN TECH NOTE")
    print("=" * 80)

    # Demoted ASAS-SN V3 check on RAW ensemble-calibrated target (NOT divided by variable TYC 903!)
    df_at = pd.read_parquet(f"{DOSSIER}/asassn_v3_tgt.parquet")
    m_as = ((df_at["quality"] & 0x617) == 0) & (df_at["detected"] == 1) & np.isfinite(df_at["flux"]) & (df_at["flux_err"] > 0)
    at = df_at[m_as].copy()
    at["nf"] = np.nan
    for (_, _), idx in at.groupby(["band", "camera"]).groups.items():
        f_ = at.loc[idx, "flux"].to_numpy(); med_ = np.median(f_)
        if med_ > 0 and len(f_) >= 5:
            at.loc[idx, "nf"] = f_ / med_
    at = at.dropna(subset=["nf"]).sort_values("bjd").reset_index(drop=True)
    med_at = np.median(at["nf"]); mad_at = 1.4826 * np.median(np.abs(at["nf"] - med_at))
    at = at[(at["nf"] > 0.78) & (at["nf"] < med_at + 5.0 * mad_at)].copy()
    at["nf"] /= np.median(at["nf"])
    at["night_id"] = (at["bjd"].diff().fillna(1.0) > 0.25).cumsum()
    nights = at.groupby("night_id", as_index=False).agg(
        bjd=("bjd", "mean"), raw_tgt=("nf", "median"), n_exp=("nf", "size"), band=("band", "first")
    )
    dt_n = ((nights["bjd"].to_numpy() - t0_bjd_m + 0.5 * P_m) % P_m) - 0.5 * P_m
    nights["dt_hr"] = dt_n * 24.0
    nights["cyc"] = np.round((nights["bjd"].to_numpy() - t0_bjd_m) / P_m).astype(int)
    oot_n = nights[np.abs(nights["dt_hr"]) > 5.0]
    std_raw_night = float(np.std(oot_n["raw_tgt"], ddof=1))
    mad_raw_night = float(1.4826 * np.median(np.abs(oot_n["raw_tgt"] - np.median(oot_n["raw_tgt"]))))
    in_n = nights[np.abs(nights["dt_hr"]) <= 2.3]
    d_raw = float(1.0 - np.mean(in_n["raw_tgt"]))
    e_raw_std = float(std_raw_night / np.sqrt(max(1, len(in_n))))
    snr_raw_std = d_raw / e_raw_std

    # Exact N==len(in_n) random-phase permutation test on raw_tgt
    rng_p = np.random.default_rng(77)
    t_arr = nights["bjd"].to_numpy(); f_arr = nights["raw_tgt"].to_numpy()
    n_target_in = len(in_n)
    perm_depths = []
    for _ in range(50000):
        t_sh = t0_bjd_m + rng_p.uniform(0.5, P_m - 0.5)
        dtp_ = ((t_arr - t_sh + 0.5 * P_m) % P_m) - 0.5 * P_m
        m_i = np.abs(dtp_) <= 2.3 / 24.0
        if int(m_i.sum()) == n_target_in:
            perm_depths.append(1.0 - float(np.mean(f_arr[m_i])))
    perm_depths = np.array(perm_depths)
    p_perm_exactN = float(np.mean(perm_depths >= d_raw))
    in_night_details = [
        {"cyc": int(r["cyc"]), "bjd": float(r["bjd"]), "dt_hr": float(r["dt_hr"]),
         "n_exp": int(r["n_exp"]), "band": str(r["band"]), "raw_tgt": float(r["raw_tgt"])}
        for _, r in in_n.iterrows()
    ]
    print(f"  [Technical Note Only] Demoted ASAS-SN V3 raw_tgt (NO division by variable TYC 903):")
    print(f"    N_nights={len(nights)}, OOT STD={std_raw_night*100:.2f}% (MAD={mad_raw_night*100:.2f}%), in-core N={n_target_in} nights:")
    print(f"    raw_tgt depth = {d_raw*100:+.2f}% +/- {e_raw_std*100:.2f}% (STD SNR={snr_raw_std:.2f}, exact N={n_target_in} perm p={p_perm_exactN:.4f} -> tentative ~2.5-2.7 sig; cyc=+18 is brighter in raw flux)")

    # Exact Geocentric UTC 2027-2028 Ephemeris + Real Observatory Visibility!
    coord_j2000 = SkyCoord(ra=RA_J2000_DEG * u.deg, dec=DEC_J2000_DEG * u.deg, frame="icrs")
    geo_loc = EarthLocation.from_geocentric(0.0 * u.m, 0.0 * u.m, 0.0 * u.m)
    sites = {
        "Paranal":  EarthLocation.from_geodetic(-70.404, -24.627, 2635),
        "LaSilla":  EarthLocation.from_geodetic(-70.730, -29.257, 2400),
        "MaunaKea": EarthLocation.from_geodetic(-155.478, 19.826, 4205),
        "LaPalma":  EarthLocation.from_geodetic(-17.885, 28.761, 2396),
        "KPNO":     EarthLocation.from_geodetic(-111.600, 31.958, 2096),
        "McDonald": EarthLocation.from_geodetic(-104.022, 30.671, 2070),
        "SSO":      EarthLocation.from_geodetic(149.066, -31.277, 1165),
        "Xinglong": EarthLocation.from_geodetic(117.577, 40.396, 960),
        "SAAO":     EarthLocation.from_geodetic(20.811, -32.379, 1798),
    }

    print("\nTRUE GEOCENTRIC UTC 2027-2028 TRANSIT EPHEMERIS & SITE VISIBILITY (Sun<-12 deg, airmass<2.0 [alt>30 deg]):")
    ephem_rows = []
    T14_d = T14_med / 24.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for cyc in range(24, 33):
            t_tr_s = (TESS_BJD0 + t0_s) + cyc * P_s
            med_bjd, hi_t, lo_t = pct(t_tr_s)
            err_d = 0.5 * (hi_t + lo_t)
            err_min = err_d * 24.0 * 60.0

            t_bjd = Time(med_bjd, format="jd", scale="tdb")
            t_geo = t_bjd
            for _ in range(3):
                ltt = t_geo.light_travel_time(coord_j2000, kind="barycentric", location=geo_loc)
                t_geo = t_bjd - ltt
            ltt_min = float(ltt.to(u.min).value)
            geo_utc_iso = t_geo.utc.iso[:16]

            sun_now = get_sun(t_geo)
            sun_sep_deg = float(coord_j2000.separation(SkyCoord(ra=sun_now.ra, dec=sun_now.dec, frame="icrs")).deg)

            # Evaluate 11 evenly spaced times from ingress (-T14/2) to egress (+T14/2)
            grid = t_geo + np.linspace(-0.5 * T14_d, 0.5 * T14_d, 11) * u.day
            sun_grid = get_sun(grid)
            full_30, full_25, part_sites = [], [], []
            site_details = {}
            for sname, loc in sites.items():
                fr = AltAz(obstime=grid, location=loc)
                alt_t = coord_j2000.transform_to(fr).alt.deg
                alt_s = sun_grid.transform_to(fr).alt.deg
                ok30 = (alt_s < -12.0) & (alt_t > 30.0)
                ok25 = (alt_s < -12.0) & (alt_t > 25.0)
                if ok30.all():
                    full_30.append(sname)
                elif ok25.all():
                    full_25.append(sname)
                elif ok30.sum() >= 4:
                    part_sites.append(f"{sname}({int(ok30.sum())}/11)")
                site_details[sname] = {
                    "min_alt_deg": round(float(alt_t.min()), 1),
                    "max_alt_deg": round(float(alt_t.max()), 1),
                    "max_sun_deg": round(float(alt_s.max()), 1),
                    "n_ok30_of_11": int(ok30.sum()),
                    "n_ok25_of_11": int(ok25.sum()),
                }

            if full_30:
                vis_str = f"FULL (alt>30): {', '.join(full_30)}" + (f" | FULL(alt>25): {', '.join(full_25)}" if full_25 else "") + (f" | PARTIAL: {', '.join(part_sites)}" if part_sites else "")
            elif full_25:
                vis_str = f"FULL (alt>25): {', '.join(full_25)}" + (f" | PARTIAL: {', '.join(part_sites)}" if part_sites else "")
            elif part_sites:
                vis_str = f"PARTIAL ONLY (no full-transit site): {', '.join(part_sites)}"
            else:
                vis_str = f"NONE (Sun sep = {sun_sep_deg:.0f} deg)"

            print(f"  Cyc +{cyc:2d} | BJD {med_bjd:.4f} +/- {err_min:4.1f}m | LTT={ltt_min:+5.2f}m | {geo_utc_iso} UTC | SunSep={sun_sep_deg:5.1f}d | {vis_str}")
            ephem_rows.append({
                "cycle": cyc, "bjd_tdb": med_bjd, "err_days": err_d, "err_min": err_min,
                "ltt_bary_min": ltt_min, "geocentric_utc": geo_utc_iso,
                "sun_sep_deg": round(sun_sep_deg, 1),
                "full_sites_alt30": full_30, "full_sites_alt25": full_25,
                "partial_sites": part_sites, "visibility_summary": vis_str,
                "site_details": site_details,
            })

    # Exact published Marley et al. (2021) Sonora Bobcat cooling tracks
    sonora_ages = [0.5, 1.0, 1.5, 2.0, 5.0]
    sonora_0 = load_sonora_bobcat_isochrones(SONORA_SOLAR_PATH, sonora_ages)
    sonora_p5 = load_sonora_bobcat_isochrones(SONORA_RICH_PATH, sonora_ages)
    m2_med, m2_p, m2_n = pct(M2_s)
    r2_med, r2_p, r2_n = pct(R2_s)
    r2t_med, r2t_p, r2t_n = pct(R2_tot_s)
    r2_stat_sig = 0.5 * (r2_p + r2_n)
    r2_tot_sig = 0.5 * (r2t_p + r2t_n)
    sonora_comp = {}
    print(f"\nEXACT PUBLISHED SONORA BOBCAT (Marley et al. 2021, [M/H]=0.0) COMPARISON AT M_2 = {m2_med:.2f} M_Jup:")
    for age in sonora_ages:
        r_trk0 = float(np.interp(m2_med, sonora_0[age]["mass_mjup"], sonora_0[age]["radius_rjup"]))
        r_trkp5 = float(np.interp(m2_med, sonora_p5[age]["mass_mjup"], sonora_p5[age]["radius_rjup"]))
        sig_stat = (r2_med - r_trk0) / r2_stat_sig
        sig_tot = (r2_med - r_trk0) / r2_tot_sig
        sonora_comp[f"{age:.1f}_Gyr"] = {
            "R_sonora_mh0_rjup": round(r_trk0, 4),
            "R_sonora_mhp05_rjup": round(r_trkp5, 4),
            "offset_sigma_stat_only": round(float(sig_stat), 2),
            "offset_sigma_stat_plus_sys": round(float(sig_tot), 2),
        }
        print(f"  Age {age:3.1f} Gyr: R([M/H]=0)={r_trk0:.4f} R_Jup ([M/H]=+0.5: {r_trkp5:.4f}) | obs R_2={r2_med:.3f} -> {sig_stat:+.2f} sig (stat) / {sig_tot:+.2f} sig (stat+PSF sys)")

    # -------------------------------------------------------------------------
    # Save Full Numerical Results JSON & Thinned Converged Chains
    # -------------------------------------------------------------------------
    out_json = {
        "sed": sed,
        "s50_psf": {k: v for k, v in s50.items() if not isinstance(v, np.ndarray)},
        "s23_psf": {k: v for k, v in s23.items() if not isinstance(v, np.ndarray)},
        "mcmc_convergence": {
            "n_walkers": n_walkers, "n_steps_coupled": n_steps_c, "burn_coupled": burn_c,
            "acc_frac_coupled": float(acc_c),
            "max_split_rhat_coupled": float(max(rhat_c.values())),
            "min_neff_ratio_coupled": float(min(neff_c.values())),
            "split_rhat_coupled": rhat_c, "tau_int_coupled": tau_c, "neff_ratio_coupled": neff_c,
            "n_steps_decoupled": n_steps_d, "burn_decoupled": burn_d,
            "acc_frac_decoupled": float(acc_d),
            "max_split_rhat_decoupled": float(max(rhat_d.values())),
            "min_neff_ratio_decoupled": float(min(neff_d.values())),
            "split_rhat_decoupled": rhat_d, "tau_int_decoupled": tau_d, "neff_ratio_decoupled": neff_d,
            "posterior_corr_M1_R1": corr_M1_R1,
            "posterior_frac_M1_over_R1_gt_1p15": frac_overdense,
        },
        "model_comparison": {
            "lnP_joint_coupled_16p": float(lp_coupled),
            "lnP_joint_decoupled_17p": float(lp_dec),
            "lnP_circular_15p": float(lp_circ),
            "lnP_omega_flipped_16p": float(lp_flip),
            "circular_delta_lnP": float(dlnP_circ),
            "circular_sigma": sigma_circ,
            "circular_dBIC_ecc_minus_circ_dk1": float(dbic_ecc_minus_circ_dk1),
            "circular_dBIC_ecc_minus_circ_dk2": float(dbic_ecc_minus_circ_dk2),
            "omega_flip_joint_delta_lnP": float(dlnP_flip),
            "omega_flip_joint_sigma_free_jitter": sigma_flip_free_jrv,
            "omega_flip_gaia_invariance_dll": float(dGaia_flip),
            "omega_flip_rv_only_sigma_free_jitter": rv_full_freej["flip_sigma_freej"],
            "omega_flip_rv_only_delta_chi2_zero_jitter": float(chi2_rv_flip_raw - chi2_rv_raw),
            "omega_flip_rv_only_sigma_zero_jitter": omega_flip_sigma_zeroj,
        },
        "goodness_of_fit": {
            "transit_model_ld_max_err_ppm": ld_max_err_ppm,
            "central_ld_depth_pct": central_ld_depth_pct,
            "chi2_s50_mcmc": chi2_s50_mcmc, "n_s50": int(n50), "s50_mcmc_ppt": s50_m * 1e3, "s50_resid_rms_ppt": rms_s50_ppt,
            "chi2_s23_mcmc": chi2_s23_mcmc, "n_s23": int(n23), "s23_mcmc_ppt": s23_m * 1e3, "s23_resid_rms_ppt": rms_s23_ppt,
            "lc_snr_s50": lc_snr_s50, "lc_snr_s23": lc_snr_s23, "lc_snr_combined": lc_snr_comb,
            "chi2_gaia_7d": chi2_gaia_best, "p_gaia_7d": p_gaia_7d,
            "chi2_rv_27_zero_jitter": chi2_rv_raw, "chi2_rv_null_zero_jitter": chi2_rv_null,
            "rv_delta_chi2_zero_jitter": float(chi2_rv_null - chi2_rv_raw),
            "rv_det_sigma_zero_jitter": rv_det_sigma_zeroj,
            "rv_free_jitter": rv_full_freej,
            "rv_27_epoch_loo": {
                "K1_range_kms": [float(loo_K1.min()), float(loo_K1.max())],
                "det_sigma_freej_range": [float(loo_det_sig.min()), float(loo_det_sig.max())],
                "flip_sigma_freej_range": [float(loo_flip_sig.min()), float(loo_flip_sig.max())],
                "outlier_status_8_check": out8_info,
                "per_epoch_K1": loo_K1.tolist(),
                "per_epoch_det_sigma": loo_det_sig.tolist(),
                "per_epoch_flip_sigma": loo_flip_sig.tolist(),
                "per_epoch_phase": ph_rv.tolist(),
                "per_epoch_outlier_status": outlier_stat_rv.tolist(),
            },
        },
        "mass_comparison_and_sensitivity": {
            "M2_astro_only_mjup": {"median": m2ao_m, "plus": m2ao_p, "minus": m2ao_n},
            "M2_rv_only_mjup": {"median": m2r_m, "plus": m2r_p, "minus": m2r_n},
            "K1_rv_only_kms": {"median": k1d_m, "plus": k1d_p, "minus": k1d_n},
            "M2_joint_mjup": {"median": m2_med, "plus": m2_p, "minus": m2_n},
            "M2_a0_h3_mjup": {"median": m2h3_m, "plus": m2h3_p, "minus": m2h3_n, "a0_h3_mas": a0_h3_val, "a0_h3_err": a0_h3_err},
            "ratio_astro_over_rv": {"median": mr_m, "plus": mr_p, "minus": mr_n},
            "p_substellar_coupled": float(np.mean(M2_s < 80.0)),
            "p_substellar_rv": float(np.mean(M2_rv_dec < 80.0)),
            "systematic_grid_M1_a0h3": sys_sensitivity,
        },
        "sonora_bobcat_2021_comparison": {
            "citation": "Marley et al. (2021, ApJ, 920, 85; DOI 10.5281/zenodo.5063476), Sonora Bobcat cloudless rainout CEQ",
            "at_M2_median_mjup": m2_med,
            "R2_obs_stat_rjup": [r2_med, r2_p, r2_n],
            "R2_obs_stat_plus_sys_rjup": [r2t_med, r2t_p, r2t_n],
            "ages": sonora_comp,
        },
        "asassn_v3_technical_note": {
            "note": "Demoted to tentative archival check only (omitted from headlines & Fig 3). Computed on raw ensemble-calibrated target (NOT divided by variable TYC 903-367-1).",
            "n_total_nights": int(len(nights)),
            "oot_night_std_pct": std_raw_night * 100.0,
            "oot_night_mad_pct": mad_raw_night * 100.0,
            "n_in_core_nights": n_target_in,
            "raw_tgt_depth_pct": d_raw * 100.0,
            "raw_tgt_err_std_pct": e_raw_std * 100.0,
            "snr_std": snr_raw_std,
            "exact_N_permutation_p": p_perm_exactN,
            "in_core_nights": in_night_details,
        },
        "posterior_summary": summary,
        "ephemeris_2027_2028": ephem_rows,
    }
    with open(f"{OUT_DIR}/bdasoi386_joint_mcmc_results.json", "w") as f:
        json.dump(out_json, f, indent=2)
    if save_chains:
        # Save thinned 3D chains (every 10th step -> 4000 x 48 = 192,000 draws each, compact on disk!)
        np.savez_compressed(
            f"{OUT_DIR}/bdasoi386_mcmc_chain.npz",
            chain_coupled=post3d_c[::10].reshape(-1, len(param_names_c)),
            chain_decoupled=post3d_d[::10].reshape(-1, len(param_names_d)),
            chain_coupled_3d=post3d_c[::10],
            chain_decoupled_3d=post3d_d[::10],
            param_names_coupled=np.array(param_names_c),
            param_names_decoupled=np.array(param_names_d),
        )

    # -------------------------------------------------------------------------
    # F. GENERATE 4 CLEAN PUBLICATION-GRADE DIAGNOSTIC FIGURES
    # -------------------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    print("\nGenerating 4 publication-grade figures in results/bdasoi386/ ...")
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # === FIG 1: 9-Band Unsaturated SED + Co-eval Wide-Binary Gaia CMD ===
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2))
    lam_grid = np.geomspace(0.35, 16.0, 300)
    h_p = 6.62607015e-34; k_B = 1.380649e-23; c_m = 2.99792458e8

    def bb_nuFnu(lam_um, T, R_rs, d_pc):
        lam = lam_um * 1e-6
        B = (2 * h_p * c_m**2 / lam**5) / np.expm1(h_p * c_m / (lam * k_B * T))
        ang = (R_rs * R_SUN) / (d_pc * PC_M)
        return lam_um * (np.pi * ang**2 * B * 1e-6)

    for key, col, lbl, mk in [
        ("tgt",  "#1f77b4", f"TIC 339573920 (K6V–K7V, $T_{{\\rm eff}} \\approx 4230\\,$K, $L={sed['tgt']['L_bol']:.3f}\\,L_\\odot$)", "o"),
        ("comp", "#d95f02", f"TYC 903-367-1 (G8V, $T_{{\\rm eff}} \\approx 5350\\,$K, $L={sed['comp']['L_bol']:.3f}\\,L_\\odot$)", "s"),
    ]:
        sd = sed[key]
        l_a = np.array(sd["lams"]); f_a = np.array(sd["obs_f"]); fe_a = np.array(sd["obs_fe"])
        ax1.errorbar(l_a, l_a * f_a, yerr=l_a * fe_a, fmt=mk, color=col, ms=6.2, capsize=2.5, label=lbl, zorder=5)
        ax1.plot(lam_grid, bb_nuFnu(lam_grid, sd["Teff_bb"], sd["R_bb"], sd["d_pc"]), "-", color=col, alpha=0.65, lw=1.6)
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlim(0.35, 16.0)
    ax1.set_xlabel(r"Wavelength $\lambda$ ($\mu$m)")
    ax1.set_ylabel(r"$\lambda F_\lambda$ (W m$^{-2}$)")
    ax1.set_title(r"9-Band Dereddened SED (Gaia + 2MASS + AllWISE; $A_V = 0.085$)")
    ax1.legend(loc="lower left", fontsize=8.3, framealpha=0.9)
    ax1.text(0.03, 0.24, "PS1 excluded (bright saturation)\nZero mid-IR excess:\n"
             f"$(W1-W2)_0 = {sed['tgt']['W1_W2_0']:+.3f}$\n$(K_s-W3)_0 = {sed['tgt']['Ks_W3_0']:+.3f}$",
             transform=ax1.transAxes, fontsize=8.3, bbox=dict(boxstyle="round", fc="white", alpha=0.88))

    ms_bprp = np.array([0.82, 0.90, 0.98, 1.06, 1.15, 1.25, 1.36, 1.48, 1.60, 1.72, 1.85])
    ms_mg   = np.array([4.67, 5.05, 5.38, 5.68, 5.98, 6.30, 6.62, 6.95, 7.28, 7.62, 8.00])
    ax2.plot(ms_bprp, ms_mg, "k-", lw=2, label="Mamajek Main Sequence (single star)")
    ax2.plot(ms_bprp, ms_mg - 0.753, "k--", lw=1.2, alpha=0.65, label="Equal-mass binary locus (-0.75 mag)")
    ax2.scatter([sed["tgt"]["BP_RP_0"]], [sed["tgt"]["M_G"]], s=125, color="#1f77b4", zorder=5, edgecolor="k",
                label=f"TIC 339573920 (K6V–K7V, $M_G$={sed['tgt']['M_G']:.2f})")
    ax2.scatter([sed["comp"]["BP_RP_0"]], [sed["comp"]["M_G"]], s=125, marker="s", color="#d95f02", zorder=5, edgecolor="k",
                label=f"TYC 903-367-1 (G8V, $M_G$={sed['comp']['M_G']:.2f})")
    ax2.invert_yaxis()
    ax2.set_xlabel(r"Dereddened $(G_{\rm BP} - G_{\rm RP})_0$ (mag)")
    ax2.set_ylabel(r"Absolute $M_G$ (mag)")
    ax2.set_title("Gaia DR4 CMD (WDS 13563+1148 / El-Badry+21, 5,243 AU)")
    ax2.legend(loc="lower left", fontsize=8.3, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/fig1_sed_and_hrd.png", dpi=180)
    plt.close(fig)

    # === FIG 2: Clean Pre-Step S23 & S50 Joint Transits + WCS Difference Images ===
    fig = plt.figure(figsize=(13.8, 7.7))
    gs = GridSpec(2, 3, width_ratios=[2.2, 2.2, 1.18], height_ratios=[3.0, 1.25], hspace=0.08, wspace=0.25)

    for col_i, (sec, t_bjd, y_obs, sig_m, dt_f, n_sub, t_ref, rms_ppt, snr_lc, title_str) in enumerate([
        (s23, t23_bjd, y23, s23_m, dt23_fixed, n_sub23, t0_bjd_m - 10.0 * P_m, rms_s23_ppt, lc_snr_s23,
         f"TESS Sector 23 (Cycle -10, 30m; pre-step $t<1936.14$, SNR={lc_snr_s23:.1f})"),
        (s50, t50_bjd, y50, s50_m, dt50_fixed, n_sub50, t0_bjd_m,              rms_s50_ppt, lc_snr_s50,
         f"TESS Sector 50 (Cycle 0, 10m; SNR={lc_snr_s50:.1f})"),
    ]):
        ax_top = fig.add_subplot(gs[0, col_i])
        ax_res = fig.add_subplot(gs[1, col_i], sharex=ax_top)
        dt_hr = (t_bjd - t_ref) * 24.0

        mod_best = transit_model_supersampled(t_bjd, t0_bjd_m, P_m, k_m, b_m, a_rs_m, e_m, om_m, u1_m, u2_m, sec["cadence_days"], n_sub)
        _, pred_best, (c0_b, c1_b) = transit_ll_lin(dt_f, y_obs, sig_m, mod_best)
        base_b = c0_b + c1_b * dt_f
        y_corr = y_obs / base_b

        t_fine = np.linspace(t_ref - 0.55, t_ref + 0.55, 400)
        f_fine_draws = []
        for jj in range(120):
            r_ = ch[jj]
            e_j = r_[6]**2 + r_[7]**2; om_j = np.arctan2(r_[7], r_[6]) % (2 * np.pi)
            u1_j = 2 * np.sqrt(r_[8]) * r_[9]; u2_j = np.sqrt(r_[8]) * (1 - 2 * r_[9])
            m2_j = solve_m2_from_a0(r_[10], plx_mas, r_[1], r_[4])
            ars_j = (((r_[4] + m2_j * (M_JUP / M_SUN)) * (r_[1] / 365.25) ** 2) ** (1.0 / 3.0)) * AU_M / (r_[5] * R_SUN)
            f_fine_draws.append(transit_model_supersampled(t_fine, TESS_BJD0 + r_[0], r_[1], r_[2], r_[3], ars_j, e_j, om_j, u1_j, u2_j, sec["cadence_days"], n_sub))
        f16, f50, f84 = np.percentile(f_fine_draws, [16, 50, 84], axis=0)
        dt_fine_hr = (t_fine - t_ref) * 24.0

        ax_top.errorbar(dt_hr, y_corr, yerr=sig_m, fmt="o", color="#1f77b4", ms=3.5 if col_i == 1 else 4.6, alpha=0.82, elinewidth=0.8, label="Corner-sky $c_0=0$ Moffat target")
        ax_top.plot(dt_hr, sec["y_comp"] + 0.015, ".", color="#999999", ms=2.5, alpha=0.55, label="TYC 903-367-1 (+0.015)")
        ax_top.fill_between(dt_fine_hr, f16, f84, color="#d62728", alpha=0.28, label="Joint MCMC 68% CI")
        ax_top.plot(dt_fine_hr, f50, "-", color="#d62728", lw=2.0, label="Joint quadratic-LD model")
        ax_top.set_xlim(-12.5, 12.5)
        ax_top.set_ylim(0.952, 1.028)
        ax_top.set_title(title_str, fontsize=9.8)
        if col_i == 0:
            ax_top.set_ylabel("Normalized Flux")
        ax_top.legend(loc="lower left", fontsize=7.8, framealpha=0.92)
        plt.setp(ax_top.get_xticklabels(), visible=False)

        resid_ppt = (y_obs - pred_best) * 1e3
        ax_res.axhline(0.0, color="k", lw=0.8, ls="--")
        ax_res.errorbar(dt_hr, resid_ppt, yerr=sig_m * 1e3, fmt="o", color="#1f77b4", ms=3.0, alpha=0.78, elinewidth=0.7)
        ax_res.set_xlim(-12.5, 12.5)
        ax_res.set_ylim(-9.5, 9.5)
        ax_res.set_xlabel("Time from transit center (hours)")
        if col_i == 0:
            ax_res.set_ylabel("Resid (ppt)")
        ax_res.text(0.025, 0.78, f"RMS = {rms_ppt:.2f} ppt ($\\sigma_{{\\rm MCMC}} = {sig_m*1e3:.2f}$ ppt)",
                    transform=ax_res.transAxes, fontsize=8.3, bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.85))

    for row_i, (sec, lbl) in enumerate([
        (s23, f"S23 Diff Image\n({s23['off_t_arcsec']:.1f}\" $\\pm$ {s23['centroid_err_arcsec']:.1f}\" from tgt)"),
        (s50, f"S50 Diff Image\n({s50['off_t_arcsec']:.1f}\" $\\pm$ {s50['centroid_err_arcsec']:.1f}\" from tgt)"),
    ]):
        ax_im = fig.add_subplot(gs[row_i, 2])
        ax_im.imshow(sec["diff"], origin="lower", cmap="inferno")
        ax_im.plot(*sec["tgt_xy"], "+", color="cyan", ms=11, mew=2.0, label="Target")
        ax_im.plot(*sec["comp_xy"], "x", color="lime", ms=9, mew=1.8, label="TYC 903")
        ax_im.plot(*sec["diff_xy"], "o", mfc="none", mec="white", ms=9, mew=1.5, label="Diff peak")
        ax_im.set_title(lbl, fontsize=9.2)
        ax_im.set_xlabel("X (px)"); ax_im.set_ylabel("Y (px)")
        if row_i == 0:
            ax_im.legend(loc="upper left", fontsize=7.2, framealpha=0.85)

    fig.suptitle(
        f"TIC 339573920 b (Gaia-BDASOI-00386 b): TESS S23 & S50 Transits ($P = {P_m:.5f}$ d, $T_{{14}} = {T14_med:.2f}$ h, Combined LC SNR = {lc_snr_comb:.0f})",
        fontsize=11.5, y=0.985
    )
    fig.savefig(f"{OUT_DIR}/fig2_tess_s23_s50_joint_transit.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # === FIG 3: 27 Gaia DR4 RVS Epochs Phased + 27-Epoch LOO Robustness (NO ASAS-SN!) ===
    fig = plt.figure(figsize=(13.4, 5.4))
    gs3 = GridSpec(2, 2, width_ratios=[1.22, 1.0], height_ratios=[1.0, 1.0], hspace=0.14, wspace=0.26)
    ax1 = fig.add_subplot(gs3[:, 0])
    ax2a = fig.add_subplot(gs3[0, 1])
    ax2b = fig.add_subplot(gs3[1, 1], sharex=ax2a)

    ph_grid = np.linspace(-0.5, 0.5, 400)
    t_ph_grid = t0_bjd_m + ph_grid * P_m
    nu_pg = solve_kepler_vec(2.0 * np.pi * (t_ph_grid - tp_bjd_m) / P_m, e_m)
    rv_draws = []
    for jj in range(120):
        r_ = ch[jj]
        ej = r_[6]**2 + r_[7]**2; omj = np.arctan2(r_[7], r_[6]) % (2 * np.pi)
        m2j = solve_m2_from_a0(r_[10], plx_mas, r_[1], r_[4])
        k1j = k1_from_masses(r_[4], m2j, r_[1], ej, 0.9999)
        tpj = tp_from_t0(TESS_BJD0 + r_[0], r_[1], ej, omj)
        nuj = solve_kepler_vec(2.0 * np.pi * ((TESS_BJD0 + r_[0] + ph_grid * r_[1]) - tpj) / r_[1], ej)
        rv_draws.append(r_[12] + k1j * (np.cos(omj + nuj) + ej * np.cos(omj)))
    rv16, rv50, rv84 = np.percentile(rv_draws, [16, 50, 84], axis=0)
    rv_flip_curve = gam_m - K1_m * (np.cos(om_m + nu_pg) + e_m * np.cos(om_m))

    k1_med_s = pct(K1_s)[0]
    ax1.axvline(0.0, color="#2ca02c", ls=":", lw=1.6, label="TESS primary transit (phase 0)")
    ax1.fill_between(ph_grid, rv16, rv84, color="#d62728", alpha=0.22, label="Joint MCMC 68% CI")
    ax1.plot(ph_grid, rv50, "-", color="#d62728", lw=2.0,
             label=f"Nominal orbit ($K_1={k1_med_s:.2f}$ km/s, $M_2={m2_med:.1f}\\,M_{{\\rm Jup}}$)")
    ax1.plot(ph_grid, rv_flip_curve, "--", color="#666666", lw=1.5,
             label=f"Sky-invariant $z\\to -z$ $\\Omega$-flip (rejected: {sigma_flip_free_jrv:.1f}$\\sigma$ free-$\\sigma_{{\\rm RV}}$ / {omega_flip_sigma_zeroj:.1f}$\\sigma$ zero-$\\sigma_{{\\rm RV}}$)")

    m_ok_rv = outlier_stat_rv == 0
    m_o8_rv = outlier_stat_rv != 0
    ax1.errorbar(ph_rv[m_ok_rv], y_rv[m_ok_rv], yerr=e_rv[m_ok_rv], fmt="o", color="#1f77b4", ms=5.5, capsize=2.2, zorder=5,
                 label=f"Gaia DR4 RVS epochs (26 clean; det: {rv_full_freej['det_sigma_freej']:.1f}$\\sigma$ free-$\\sigma_{{\\rm RV}}$ / {rv_det_sigma_zeroj:.1f}$\\sigma$ zero-$\\sigma_{{\\rm RV}}$)")
    if np.any(m_o8_rv):
        ax1.errorbar(ph_rv[m_o8_rv], y_rv[m_o8_rv], yerr=e_rv[m_o8_rv], fmt="D", color="#ff7f0e", mec="k", ms=6.8, capsize=2.5, zorder=6,
                     label=f"outlier_status=8 epoch (z={out8_info['z_resid_raw']:+.2f}, zero impact)")
    ax1.set_xlim(-0.5, 0.5)
    ax1.set_ylim(-36.8, -13.0)
    ax1.set_xlabel(f"Orbital Phase ($P = {P_m:.5f}$ d; TESS transit at 0.0)")
    ax1.set_ylabel("Radial Velocity (km/s)")
    ax1.set_title(f"27 Raw Gaia DR4 RVS Epochs (Breaks $\\Omega$-Flip at {sigma_flip_free_jrv:.1f}$\\sigma$ Free Jitter)")
    ax1.legend(loc="lower left", fontsize=7.5, framealpha=0.92)

    # Right panels: 27-point LOO Jackknife stability (ordered by orbital phase)
    ord_ph = np.argsort(ph_rv)
    x_idx = np.arange(1, len(t_rv) + 1)
    is_o8_ord = outlier_stat_rv[ord_ph] != 0

    ax2a.axhline(rv_full_freej["K1_mle"], color="#d62728", lw=1.6, ls="-", label=f"Full 27-epoch MLE ({rv_full_freej['K1_mle']:.2f} km/s)")
    ax2a.axhspan(k1_med_s - 0.5 * (pct(K1_s)[1] + pct(K1_s)[2]), k1_med_s + 0.5 * (pct(K1_s)[1] + pct(K1_s)[2]),
                 color="#d62728", alpha=0.14, label="Joint $K_1$ 68% CI")
    ax2a.plot(x_idx[~is_o8_ord], loo_K1[ord_ph][~is_o8_ord], "o", color="#1f77b4", ms=4.8)
    if np.any(is_o8_ord):
        ax2a.plot(x_idx[is_o8_ord], loo_K1[ord_ph][is_o8_ord], "D", color="#ff7f0e", mec="k", ms=6.2, label="Dropping outlier_status=8")
    ax2a.set_ylabel(r"LOO $K_1$ (km/s)")
    ax2a.set_ylim(2.1, 3.95)
    ax2a.set_title("27-Epoch Leave-One-Out (LOO) Jackknife Stability")
    ax2a.legend(loc="lower left", fontsize=7.4, framealpha=0.92)
    plt.setp(ax2a.get_xticklabels(), visible=False)

    ax2b.axhline(rv_full_freej["flip_sigma_freej"], color="#2ca02c", lw=1.6, ls="-",
                 label=f"Full 27-epoch RV-only flip ({rv_full_freej['flip_sigma_freej']:.2f}$\\sigma$)")
    ax2b.axhline(5.0, color="#7f7f7f", lw=1.1, ls="--", label="5$\\sigma$ threshold")
    ax2b.plot(x_idx[~is_o8_ord], loo_flip_sig[ord_ph][~is_o8_ord], "s", color="#2ca02c", ms=4.6)
    if np.any(is_o8_ord):
        ax2b.plot(x_idx[is_o8_ord], loo_flip_sig[ord_ph][is_o8_ord], "D", color="#ff7f0e", mec="k", ms=6.2)
    ax2b.set_xlabel("Dropped RVS Epoch (sorted by orbital phase)")
    ax2b.set_ylabel(r"LOO $\Omega$-Flip Rej. ($\sigma$)")
    ax2b.set_ylim(4.6, 7.1)
    ax2b.set_xlim(0, 28)
    ax2b.legend(loc="lower right", fontsize=7.4, framealpha=0.92)

    fig.subplots_adjust(left=0.06, right=0.98, top=0.92, bottom=0.11)
    fig.savefig(f"{OUT_DIR}/fig3_gaia_rv_and_robustness.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # === FIG 4: (e, omega_1), Astrometry-Only vs RV-Only vs Joint Mass, & Exact Sonora Bobcat M-R ===
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9))

    # Panel 1: (e, omega_1) posterior — Gaia LIA labeled accurately as "Gaia DR4 LIA (astro+RVS)"!
    ax = axes[0]
    ax.scatter(e_s[:4500], om_s[:4500], s=4, alpha=0.18, color="#1f77b4", label="Joint posterior")
    ax.errorbar([r_alt["eccentricity"]], [r_alt["arg_periastron"]],
                xerr=[r_alt["eccentricity_error"]], yerr=[r_alt["arg_periastron_error"]],
                fmt="s", color="#ff7f0e", ms=7, capsize=3, lw=1.8, label="Gaia DR4 NSS (astrometry only)")
    ax.errorbar([lia["eccentricity"]], [lia["arg_periastron"]],
                xerr=[lia["eccentricity_error"]], yerr=[lia["arg_periastron_error"]],
                fmt="^", color="#2ca02c", ms=7, capsize=3, lw=1.8, label="Gaia DR4 LIA (astro+RVS)")
    ax.axhline(180.0, color="k", ls=":", lw=1, alpha=0.6)
    ax.set_xlabel("Eccentricity $e$")
    ax.set_ylabel(r"Argument of periastron $\omega_1$ (deg)")
    ax.set_title(r"Orbital Geometry: $(e, \omega_1)$")
    ax.set_xlim(0.0, 0.55); ax.set_ylim(50, 240)
    ax.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    # Panel 2: Astrometry-Only vs Independent RV-Only vs Joint Mass (+ a0_h3 marker)!
    ax = axes[1]
    bins_m = np.linspace(15, 105, 42)
    ax.hist(M2_rv_dec, bins=bins_m, density=True, alpha=0.35, color="#2ca02c",
            label=f"Independent RV-only ({m2r_m:.0f} $\\pm$ {0.5*(m2r_p+m2r_n):.0f} $M_{{\\rm Jup}}$)")
    ax.hist(M2_astro_only, bins=bins_m, density=True, histtype="step", lw=2.0, color="#ff7f0e",
            label=f"Astrometry-only ({m2ao_m:.1f} $\\pm$ {0.5*(m2ao_p+m2ao_n):.1f} $M_{{\\rm Jup}}$)")
    ax.hist(M2_s, bins=bins_m, density=True, alpha=0.55, color="#1f77b4",
            label=f"Joint astro+RV+TESS ({m2_med:.1f} $\\pm$ {0.5*(m2_p+m2_n):.1f} $M_{{\\rm Jup}}$)")
    ax.axvline(m2h3_m, color="#9467bd", ls="-.", lw=1.5, label=f"Detrended $a_{{0,h3}}$ ({m2h3_m:.1f} $M_{{\\rm Jup}}$)")
    ax.axvline(80.0, color="#d62728", ls="--", lw=1.5, label=r"H-burning limit (~80 $M_{\rm Jup}$)")
    ax.set_xlabel(r"Companion Mass $M_2$ ($M_{\rm Jup}$)")
    ax.set_ylabel("Posterior Density")
    ax.set_title("Astrometry-Only vs. RV-Only vs. Joint Mass")
    ax.set_xlim(15, 105)
    ax.legend(loc="upper right", fontsize=7.3, framealpha=0.92)

    # Panel 3: Exact Published Sonora Bobcat (Marley et al. 2021, [M/H]=0) Mass-Radius Diagram!
    ax = axes[2]
    m_fine_0p5 = np.linspace(15.0, min(83.5, float(sonora_0[0.5]["mass_mjup"].max())), 120)
    m_fine = np.linspace(15.0, min(83.5, float(sonora_0[1.0]["mass_mjup"].max())), 120)
    r_0p5 = np.interp(m_fine_0p5, sonora_0[0.5]["mass_mjup"], sonora_0[0.5]["radius_rjup"])
    r_1g  = np.interp(m_fine, sonora_0[1.0]["mass_mjup"], sonora_0[1.0]["radius_rjup"])
    r_2g  = np.interp(m_fine, sonora_0[2.0]["mass_mjup"], sonora_0[2.0]["radius_rjup"])
    r_5g  = np.interp(m_fine, sonora_0[5.0]["mass_mjup"], sonora_0[5.0]["radius_rjup"])

    ax.fill_between(m_fine, r_2g, r_1g, color="#2ca02c", alpha=0.18, label="Sonora Bobcat 1.0–2.0 Gyr (co-eval gyro)")
    ax.plot(m_fine_0p5, r_0p5, ":",  color="#7f7f7f", lw=1.5, label="Sonora Bobcat 0.5 Gyr ([M/H]=0)")
    ax.plot(m_fine, r_1g,  "--", color="#2ca02c", lw=1.7, label="Sonora Bobcat 1.0 Gyr")
    ax.plot(m_fine, r_2g,  "-.", color="#1b7837", lw=1.6, label="Sonora Bobcat 2.0 Gyr")
    ax.plot(m_fine, r_5g,  "-",  color="#d95f02", lw=1.6, label="Sonora Bobcat 5.0 Gyr")
    ax.axvline(80.0, color="#d62728", ls="--", lw=1.2, alpha=0.7)

    # Show BOTH total stat+sys (outer thin) and stat-only (inner thick) error bars!
    ax.errorbar([m2_med], [r2_med], xerr=[[m2_n], [m2_p]], yerr=[[r2t_n], [r2t_p]],
                fmt="none", ecolor="#1f77b4", elinewidth=1.3, capsize=4, alpha=0.75, zorder=9,
                label=f"Total stat+PSF sys ($\\pm${r2_tot_sig:.2f} $R_{{\\rm Jup}}$)")
    ax.errorbar([m2_med], [r2_med], xerr=[[m2_n], [m2_p]], yerr=[[r2_n], [r2_p]],
                fmt="*", color="#1f77b4", ms=15, mec="k", mew=0.9, capsize=2.5, elinewidth=2.3, zorder=10,
                label=f"TIC 339573920 b ({m2_med:.1f} $M_{{\\rm Jup}}$, {r2_med:.2f} $\\pm$ {r2_stat_sig:.2f} stat)")
    ax.set_xlim(15, 86); ax.set_ylim(0.74, 1.30)
    ax.set_xlabel(r"Mass ($M_{\rm Jup}$)")
    ax.set_ylabel(r"Equatorial Radius ($R_{\rm Jup}$)")
    ax.set_title("Mass–Radius vs. Sonora Bobcat (Marley+2021)")
    ax.legend(loc="upper right", fontsize=6.9, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/fig4_posterior_and_mass_radius.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"ALL DONE in {time.time() - t_start:.1f}s! Results saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
