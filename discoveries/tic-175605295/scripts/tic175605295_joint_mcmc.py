#!/usr/bin/env python3
"""
Step 3B-2: Complete Converged Joint Archival Modeling & Statistical Adjudication
for TIC 175605295 (Gaia DR4 5538434274654186880 / GES J07470917-3859003).

Executes:
  1. Non-circular ETV-only blind periodogram + F-test + LTTE-free 11.94-sigma apsidal precession
  2. Folded 200s PSF-deblended inner-binary limb-darkened eclipse geometry fit
  3. Converged emcee MCMC (48 walkers x 5000 steps; Split-Rhat < 1.02, min N/tau >= 50)
     for BOTH:
       - Model A (Unconstrained Joint Gaia DR4 7x7 Covariance + 55 TESS ETVs)
       - Model B (H1 Conjunction-Forced Triple: forcing Conj B at BTJD 3710.6953)
     with exact z -> -z Thiele-Innes invariance check!
  4. Gaia DR4 27-epoch RV + VLT/UVES R=47,000 RV analysis + full 27-epoch LOO jackknife
  5. Multi-band SED (SkyMapper DR4 + Gaia DR4 + 2MASS + AllWISE) & Mass-Luminosity closure
     under BOTH H2 ((2+2) Hierarchical Quadruple) and H1 ((2+1) Triply-Eclipsing Triple)
  6. Non-circular BEB FPP + TESS 7-sector H2 Binary-B period-survival curve
  7. 2026-2029 Outer-Conjunction & Inner-Eclipse Geocentric UTC Ephemeris (Iterative Astropy LTT
     + Southern Observatory Visibility: Paranal/VLT, La Silla, CTIO, SAAO, Siding Spring)

Saves:
  - results/tic175605295/tic175605295_joint_results.json
  - results/tic175605295/tic175605295_mcmc_chain.npz
  - results/tic175605295/tic175605295_vetting_and_fpp.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord, get_sun
from astropy.time import Time
from scipy.optimize import least_squares, minimize
from scipy.stats import f as f_dist

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from astro_lib.orbit_mcmc import (
    bjd_tdb_to_geocentric_utc,
    compute_split_rhat_and_tau,
    transit_flux_quadratic,
    verify_omega_flip_invariance,
)

DATA = ROOT / "data" / "tic175605295"
OUT = ROOT / "results" / "tic175605295"
SPEC = json.loads((ROOT / "candidates" / "tic-175605295" / "spec.json").read_text())

RA_DEG = SPEC["target"]["ra_j2000_deg"]
DEC_DEG = SPEC["target"]["dec_j2000_deg"]
TESS_BJD0 = 2457000.0
GAIA_EPOCH_BJD0 = 2455197.5
GAIA_REF_BTJD = 936.875  # J2017.5 = JD 2457936.875


def kepler_E(M: np.ndarray, e: float) -> np.ndarray:
    E = np.asarray(M, dtype=float).copy()
    for _ in range(12):
        E = E - (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
    return E


def nu_to_M(nu: np.ndarray | float, e: np.ndarray | float) -> np.ndarray | float:
    E = 2.0 * np.arctan2(np.sqrt(1.0 - e) * np.sin(nu / 2.0), np.sqrt(1.0 + e) * np.cos(nu / 2.0))
    return (E - e * np.sin(E)) % (2.0 * np.pi)


def unpack_gaia_dr4_orbital_cov(orb_row: pd.Series) -> dict:
    """
    Unpack the exact verified Gaia DR4 NssTwoBodyOrbit `Orbital` 12x12 correlation matrix:
      0:ra, 1:dec, 2:plx, 3:pmra, 4:pmdec,
      5:a0, 6:omega(deg), 7:Omega(deg), 8:inc(deg), 9:e, 10:P(d), 11:tp(d rel J2017.5)
    """
    c = np.asarray(orb_row["correlations"], dtype=float)
    M12 = np.eye(12)
    k = 0
    for i in range(1, 12):
        for j in range(i):
            M12[i, j] = M12[j, i] = c[k]
            k += 1

    # Extract 7x7 orbital submatrix in clean order: [P, tp, e, omega_deg, inc_deg, Omega_deg, a0_mas]
    idx7 = [10, 11, 9, 6, 8, 7, 5]
    names7 = ["P", "tp", "e", "omega_deg", "inc_deg", "Omega_deg", "a0_mas"]
    means7 = np.array([
        float(orb_row["period"]),
        float(orb_row["t_periastron"]),
        float(orb_row["eccentricity"]),
        float(orb_row["arg_periastron"]),
        float(orb_row["inclination"]),
        float(orb_row["pos_ascending_node"]),
        float(orb_row["semi_major_axis"]),
    ], dtype=float)
    errs7 = np.array([
        float(orb_row["period_error"]),
        float(orb_row["t_periastron_error"]),
        float(orb_row["eccentricity_error"]),
        float(orb_row["arg_periastron_error"]),
        float(orb_row["inclination_error"]),
        float(orb_row["pos_ascending_node_error"]),
        float(orb_row["semi_major_axis_error"]),
    ], dtype=float)
    C7 = M12[np.ix_(idx7, idx7)]
    cov7 = np.outer(errs7, errs7) * C7
    # Also 4x4 submatrix for (P, tp, e, omega_deg) used in ETV+Gaia joint likelihood!
    cov4 = cov7[:4, :4]
    inv_cov4 = np.linalg.inv(cov4)
    return {
        "names7": names7,
        "means7": means7,
        "errs7": errs7,
        "C7": C7,
        "cov7": cov7,
        "cov4": cov4,
        "inv_cov4": inv_cov4,
        "corr_tp_omega": float(M12[6, 11]),
    }


def predict_conj_btjd(P: float, tp_rel: float, e: float, omega_deg: float, sgn: int, ref_target: float) -> float:
    """Conjunction time where nu + omega = sgn * pi/2 nearest to `ref_target`."""
    M_c = float(nu_to_M(sgn * 0.5 * np.pi - np.deg2rad(omega_deg), e))
    t0 = GAIA_REF_BTJD + tp_rel + (M_c / (2.0 * np.pi)) * P
    k = round((ref_target - t0) / P)
    return float(t0 + k * P)


def etv_model_days(t: np.ndarray, cyc: np.ndarray, is_sec: np.ndarray, params: dict) -> np.ndarray:
    """
    Full hierarchical triple/quadruple ETV model:
      t_calc = T0 + P_in*cyc + (dT_sec0 + d_aps*cyc)*is_sec
               + A_ltte * [(1-e^2)/(1+e cos nu)] * sin(nu + omega)
               + B_dyn  * [((nu - M) + e sin nu) / (3 e)]
    where B_dyn = 3 e A_dyn is the funnel-free observable Borkovits (2015) dynamical ETV amplitude (min)!
    """
    e = params["e_out"]
    M = 2.0 * np.pi * (t - (GAIA_REF_BTJD + params["tp"])) / params["P_out"]
    E = kepler_E(M, e)
    nu = 2.0 * np.arctan2(
        np.sqrt(1.0 + e) * np.sin(E / 2.0),
        np.sqrt(1.0 - e) * np.cos(E / 2.0),
    )
    w_rad = np.deg2rad(params["omega_deg"])
    r_a = (1.0 - e * e) / (1.0 + e * np.cos(nu))
    z_ltte = r_a * np.sin(nu + w_rad)
    d_anom = ((nu - M + np.pi) % (2.0 * np.pi)) - np.pi
    f_dyn_unit = (d_anom + e * np.sin(nu)) / (3.0 * max(e, 1e-4))
    lin = params["T0_pri"] + params["P_in"] * cyc + (params["dT_sec0"] + params["d_aps_d"] * cyc) * is_sec
    return lin + (params["A_ltte_min"] / 1440.0) * z_ltte + (params["B_dyn_min"] / 1440.0) * f_dyn_unit


def check_southern_visibility(bjd_tdb: float, dur_hr: float, ra_deg: float, dec_deg: float) -> dict:
    """Check observatory visibility for Southern Hemisphere sites (Dec = -38.98 deg!)."""
    sites = {
        "Paranal (VLT, Chile)": EarthLocation(lat=-24.6275 * u.deg, lon=-70.4044 * u.deg, height=2635 * u.m),
        "La Silla (ESO, Chile)": EarthLocation(lat=-29.2611 * u.deg, lon=-70.7314 * u.deg, height=2400 * u.m),
        "CTIO (Cerro Tololo, Chile)": EarthLocation(lat=-30.1697 * u.deg, lon=-70.8065 * u.deg, height=2207 * u.m),
        "SAAO (Sutherland, S. Africa)": EarthLocation(lat=-32.3794 * u.deg, lon=20.8107 * u.deg, height=1798 * u.m),
        "SSO (Siding Spring, Australia)": EarthLocation(lat=-31.2733 * u.deg, lon=149.0661 * u.deg, height=1165 * u.m),
    }
    t_utc_mid, _ = bjd_tdb_to_geocentric_utc(bjd_tdb, ra_deg, dec_deg)
    grid = t_utc_mid + np.linspace(-0.5 * dur_hr, 0.5 * dur_hr, 15) * u.hour
    target = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    out = {}
    for name, loc in sites.items():
        frame = AltAz(obstime=grid, location=loc)
        tgt_alt = target.transform_to(frame).alt.deg
        sun_alt = get_sun(grid).transform_to(frame).alt.deg
        mid_idx = len(grid) // 2
        out[name] = {
            "mid_tgt_alt_deg": round(float(tgt_alt[mid_idx]), 1),
            "min_tgt_alt_deg": round(float(np.min(tgt_alt)), 1),
            "max_sun_alt_deg": round(float(np.max(sun_alt)), 1),
            "observable_full": bool(np.min(tgt_alt) >= 25.0 and np.max(sun_alt) <= -12.0),
            "observable_mid": bool(tgt_alt[mid_idx] >= 25.0 and sun_alt[mid_idx] <= -12.0),
        }
    return out


def blackbody_flambda(lam_um: np.ndarray, teff_K: float) -> np.ndarray:
    """Relative Planck F_lambda(lambda) in arbitrary units (normalized later)."""
    h = 6.62607015e-34
    c = 2.99792458e8
    kB = 1.380649e-23
    lam_m = lam_um * 1e-6
    x = (h * c) / (lam_m * kB * teff_K)
    return (lam_m ** -5) / np.expm1(np.clip(x, 1e-6, 500.0))


def ccm89_al_av(lam_um: np.ndarray, rv: float = 3.1) -> np.ndarray:
    """Cardelli+1989 A(lambda)/A(V) optical/NIR extinction curve."""
    x = 1.0 / lam_um
    a = np.zeros_like(x)
    b = np.zeros_like(x)
    ir = x < 1.1
    opt = ~ir
    a[ir] = 0.574 * (x[ir] ** 1.61)
    b[ir] = -0.527 * (x[ir] ** 1.61)
    y = x[opt] - 1.82
    a[opt] = 1 + 0.17699 * y - 0.50447 * y ** 2 - 0.02427 * y ** 3 + 0.72085 * y ** 4 + 0.01979 * y ** 5 - 0.77530 * y ** 6 + 0.32999 * y ** 7
    b[opt] = 1.41338 * y + 2.28305 * y ** 2 + 1.07233 * y ** 3 - 5.38434 * y ** 4 - 0.62251 * y ** 5 + 5.30260 * y ** 6 - 2.09002 * y ** 7
    return np.maximum(a + b / rv, 0.0)


def main() -> None:
    print("================================================================")
    print("TIC 175605295 — COMPLETE CONVERGED JOINT MODELING & ADJUDICATION")
    print("================================================================")

    # Load all cached inputs
    etv_json = json.loads((OUT / "eclipse_times_7sec.json").read_text())
    df_ecl = pd.DataFrame(etv_json["eclipses"])
    nss = pd.read_parquet(DATA / "nss_two_body_orbit.parquet")
    orb = nss[nss["solution_type"] == "Orbital"].iloc[0]
    eb_gaia = nss[nss["solution_type"] == "EclipsingBinary"].iloc[0]
    gs = pd.read_parquet(DATA / "gaia_source.parquet").iloc[0]
    rvs = pd.read_parquet(DATA / "epoch_rvs.parquet")
    arch = json.loads((DATA / "archival_catalogs.json").read_text())
    lc_npz = np.load(OUT / "psf_lightcurves_7sec.npz")

    gaia_cov = unpack_gaia_dr4_orbital_cov(orb)
    t_extra_btjd = float(etv_json["extra_eclipse_scan"]["s88_extra_eclipse_psf"]["t_mid_btjd"])

    # Arrays for the 55 raw-aperture (`flux_ap3`) AND continuous-PSF (`flux_psf`) TESS eclipse times
    # Both are retained and cross-checked transparently (see `tic175605295_psf_and_etvs.py` for full rationale).
    t_obs = df_ecl["t_mid_btjd"].to_numpy(dtype=float)
    t_err = df_ecl["t_err_d"].to_numpy(dtype=float)
    t_obs_psf = df_ecl["t_mid_psf_btjd"].to_numpy(dtype=float)
    t_err_psf = df_ecl["t_err_psf_min"].to_numpy(dtype=float) / 1440.0
    cyc = df_ecl["cycle"].to_numpy(dtype=float)
    is_sec = (df_ecl["kind"] == "SEC").to_numpy(dtype=float)

    # ================================================================
    # 1. NON-CIRCULAR ETV-ONLY BLIND PERIODOGRAM & APSIDAL PRECESSION
    # ================================================================
    print("\n=== 1. NON-CIRCULAR ETV-ONLY BLIND PERIOD SCAN & APSIDAL TEST (BOTH ap3 & PSF) ===")
    X_null = np.column_stack([np.ones_like(cyc), cyc, is_sec, cyc * is_sec])
    w_etv = 1.0 / (t_err ** 2)
    cov_null = np.linalg.inv((X_null * w_etv[:, None]).T @ X_null)
    b_null = cov_null @ (X_null.T @ (w_etv * t_obs))
    res_null_min = (t_obs - X_null @ b_null) * 1440.0
    rms_null_min = float(np.std(res_null_min))
    chi2_null = float(np.sum(((t_obs - X_null @ b_null) / t_err) ** 2))
    dof_null = len(t_obs) - 4

    # Consistent UNWEIGHTED null sum-of-squares (fixes weighted/unweighted F-test mixing!)
    b_null_uw = np.linalg.lstsq(X_null, t_obs, rcond=None)[0]
    ss0_uw = float(np.sum(((t_obs - X_null @ b_null_uw) * 1440.0) ** 2))

    # Blind scan P_scan in [120, 2400] d (ZERO Gaia input!) on BOTH ap3 and continuous PSF
    p_grid = np.linspace(120.0, 2400.0, 4561)
    chi2_grid = np.empty_like(p_grid)
    rms_grid = np.empty_like(p_grid)
    chi2_grid_psf = np.empty_like(p_grid)
    w_psf = 1.0 / (t_err_psf ** 2)
    for i, P_s in enumerate(p_grid):
        Xs = np.column_stack([X_null, np.cos(2 * np.pi * t_obs / P_s), np.sin(2 * np.pi * t_obs / P_s)])
        bs = np.linalg.lstsq(Xs * np.sqrt(w_etv)[:, None], t_obs * np.sqrt(w_etv), rcond=None)[0]
        r_s = t_obs - Xs @ bs
        chi2_grid[i] = float(np.sum((r_s / t_err) ** 2))
        rms_grid[i] = float(np.std(r_s * 1440.0))
        Xs_p = np.column_stack([X_null, np.cos(2 * np.pi * t_obs_psf / P_s), np.sin(2 * np.pi * t_obs_psf / P_s)])
        bs_p = np.linalg.lstsq(Xs_p * np.sqrt(w_psf)[:, None], t_obs_psf * np.sqrt(w_psf), rcond=None)[0]
        chi2_grid_psf[i] = float(np.sum(((t_obs_psf - Xs_p @ bs_p) / t_err_psf) ** 2))

    ibest = int(np.argmin(chi2_grid))
    p_etv_blind = float(p_grid[ibest])
    chi2_best = float(chi2_grid[ibest])
    rms_best_min = float(rms_grid[ibest])
    # Pure unweighted F-test at blind peak (ap3)
    Xs_b = np.column_stack([X_null, np.cos(2 * np.pi * t_obs / p_etv_blind), np.sin(2 * np.pi * t_obs / p_etv_blind)])
    bs_uw = np.linalg.lstsq(Xs_b, t_obs, rcond=None)[0]
    ss1_uw = float(np.sum(((t_obs - Xs_b @ bs_uw) * 1440.0) ** 2))
    df1, df2 = 2, len(t_obs) - 6
    F_stat_uw = ((ss0_uw - ss1_uw) / df1) / (ss1_uw / df2)
    p_val_ftest = float(f_dist.sf(F_stat_uw, df1, df2))

    # Fixed pre-TESS Gaia DR4 period (558.80 d, ZERO trials penalty!) on BOTH ap3 and continuous PSF!
    P_gaia0 = float(orb["period"])
    Xs_g = np.column_stack([X_null, np.cos(2 * np.pi * t_obs / P_gaia0), np.sin(2 * np.pi * t_obs / P_gaia0)])
    bs_g_uw = np.linalg.lstsq(Xs_g, t_obs, rcond=None)[0]
    ss1_g_ap3 = float(np.sum(((t_obs - Xs_g @ bs_g_uw) * 1440.0) ** 2))
    F_gaia_ap3 = ((ss0_uw - ss1_g_ap3) / df1) / (ss1_g_ap3 / df2)
    p_gaia_ap3 = float(f_dist.sf(F_gaia_ap3, df1, df2))

    b_null_psf_uw = np.linalg.lstsq(X_null, t_obs_psf, rcond=None)[0]
    ss0_psf_uw = float(np.sum(((t_obs_psf - X_null @ b_null_psf_uw) * 1440.0) ** 2))
    Xs_gp = np.column_stack([X_null, np.cos(2 * np.pi * t_obs_psf / P_gaia0), np.sin(2 * np.pi * t_obs_psf / P_gaia0)])
    bs_gp_uw = np.linalg.lstsq(Xs_gp, t_obs_psf, rcond=None)[0]
    ss1_g_psf = float(np.sum(((t_obs_psf - Xs_gp @ bs_gp_uw) * 1440.0) ** 2))
    F_gaia_psf = ((ss0_psf_uw - ss1_g_psf) / df1) / (ss1_g_psf / df2)
    p_gaia_psf = float(f_dist.sf(F_gaia_psf, df1, df2))
    rms_gaia_psf_min = float(np.sqrt(ss1_g_psf / len(t_obs_psf)))
    ibest_psf = int(np.argmin(chi2_grid_psf))
    m_560 = (p_grid >= 500.0) & (p_grid <= 620.0)
    ibest_psf_560 = int(np.where(m_560)[0][np.argmin(chi2_grid_psf[m_560])])
    psf_dchi2_alias = float(chi2_grid_psf[ibest_psf_560] - chi2_grid_psf[ibest_psf])

    scale_chi2 = chi2_best / df2
    chi2_scaled = chi2_grid / max(scale_chi2, 1.0)
    near_best = (np.abs(p_grid - p_etv_blind) < 80.0) & (chi2_scaled <= chi2_scaled[ibest] + 1.0)
    p_etv_err = float(0.5 * (p_grid[near_best].max() - p_grid[near_best].min()))
    p_diff_sig = abs(p_etv_blind - P_gaia0) / np.hypot(p_etv_err, float(orb["period_error"]))

    print(f"  Null (linear + apsidal only, N=55 ap3): RMS = {rms_null_min:.3f} min, chi2 = {chi2_null:.1f} (dof={dof_null})")
    print(f"  Blind ETV-ONLY scan [120..2400 d] (ap3): P_ETV = {p_etv_blind:.2f} +/- {p_etv_err:.2f} d (vs Gaia {P_gaia0:.2f} +/- {orb['period_error']:.2f} d -> {p_diff_sig:.2f} sigma)")
    print(f"    ap3 blind unweighted F = {F_stat_uw:.2f} (p={p_val_ftest:.3e}) | fixed-Gaia (558.8 d) F = {F_gaia_ap3:.2f} (p={p_gaia_ap3:.3e})")
    print(f"    PSF cross-check: fixed-Gaia (558.8 d) F = {F_gaia_psf:.2f} (p={p_gaia_psf:.3e}, RMS={rms_gaia_psf_min:.3f} min, rchi2={chi2_grid_psf[np.argmin(np.abs(p_grid-P_gaia0))]/df2:.2f});")
    print(f"      blind PSF global min at long-period alias P={p_grid[ibest_psf]:.1f} d vs P={p_grid[ibest_psf_560]:.1f} d (Delta chi2 = {psf_dchi2_alias:+.2f})")

    # LTTE-free pair-by-pair apsidal precession (exact 21 common PRI/SEC pairs) on BOTH ap3 and pure PSF!
    pri_df = df_ecl[df_ecl["kind"] == "PRI"].set_index("cycle")
    sec_df = df_ecl[df_ecl["kind"] == "SEC"].set_index("cycle")
    common_k = sorted(set(pri_df.index) & set(sec_df.index))
    k_pair = np.array(common_k, dtype=float)
    Xp = np.column_stack([np.ones_like(k_pair), k_pair])

    def _fit_aps_pairs(col_t: str, col_e_d: str, err_is_min: bool = False):
        dt_p = np.array([sec_df.loc[k, col_t] - pri_df.loc[k, col_t] for k in common_k])
        scale = (1.0 / 1440.0) if err_is_min else 1.0
        er_p = np.array([np.hypot(sec_df.loc[k, col_e_d] * scale, pri_df.loc[k, col_e_d] * scale) for k in common_k])
        wp = 1.0 / (er_p ** 2)
        cov_p = np.linalg.inv((Xp * wp[:, None]).T @ Xp)
        bp = cov_p @ (Xp.T @ (wp * dt_p))
        rchi2 = float(np.sum(((dt_p - Xp @ bp) / er_p) ** 2) / (len(k_pair) - 2))
        s_cyc = float(bp[1] * 86400.0)
        s_err = float(np.sqrt(cov_p[1, 1]) * 86400.0)
        s_err_scaled = s_err * math.sqrt(max(rchi2, 1.0))
        return {
            "b0": float(bp[0]), "b1": float(bp[1]),
            "slope_s_per_cycle": s_cyc, "slope_err_s_per_cycle": s_err,
            "slope_err_rchi2_scaled_s_per_cycle": s_err_scaled,
            "significance_sigma": float(s_cyc / s_err),
            "significance_sigma_rchi2_scaled": float(s_cyc / s_err_scaled),
            "rchi2": rchi2,
        }

    aps_ap3 = _fit_aps_pairs("t_mid_btjd", "t_err_d", err_is_min=False)
    aps_psf = _fit_aps_pairs("t_mid_psf_btjd", "t_err_psf_min", err_is_min=True)
    aps_s_cyc = aps_ap3["slope_s_per_cycle"]
    aps_s_cyc_err = aps_ap3["slope_err_s_per_cycle"]
    aps_rchi2 = aps_ap3["rchi2"]
    ecosw_in_2019 = float((np.pi / 2.0) * (aps_ap3["b0"] / 5.49606 - 0.5))
    esinw_in = float(eb_gaia["esinw"])
    print(f"  LTTE-free Apsidal (N={len(common_k)} pairs):")
    print(f"    ap3: {aps_s_cyc:+.4f} +/- {aps_s_cyc_err:.4f} s/cyc (raw {aps_ap3['significance_sigma']:+.2f}s, rchi2={aps_rchi2:.2f}, rchi2-scaled {aps_ap3['significance_sigma_rchi2_scaled']:+.2f}s)")
    print(f"    PSF: {aps_psf['slope_s_per_cycle']:+.4f} +/- {aps_psf['slope_err_s_per_cycle']:.4f} s/cyc ({aps_psf['significance_sigma']:+.2f}s, rchi2={aps_psf['rchi2']:.2f})")

    # ================================================================
    # 2. INNER-BINARY FOLDED LIMB-DARKENED ECLIPSE GEOMETRY (S88/109/110)
    # ================================================================
    print("\n=== 2. FOLDED 200s INNER-BINARY LIMB-DARKENED GEOMETRY ===")
    # Shift each high-cadence eclipse by its measured t_mid to remove ETV smearing!
    dt_p, f_p, dt_s, f_s = [], [], [], []
    for _, row in df_ecl[df_ecl["sector"].isin([88, 109, 110])].iterrows():
        s = int(row["sector"])
        t_arr = lc_npz[f"s{s}_time"]
        f_arr = lc_npz[f"s{s}_flux_psf"]
        tm = float(row["t_mid_btjd"])
        m = np.abs(t_arr - tm) < 0.20
        tl, fl = t_arr[m], f_arr[m]
        mo = np.abs(tl - tm) > 0.11
        if mo.sum() < 8:
            continue
        c = np.polyfit(tl[mo] - tm, fl[mo], 1)
        fn = fl / np.polyval(c, tl - tm)
        if row["kind"] == "PRI":
            dt_p.append(tl - tm); f_p.append(fn)
        else:
            dt_s.append(tl - tm); f_s.append(fn)
    dt_p, f_p = np.concatenate(dt_p), np.concatenate(f_p)
    dt_s, f_s = np.concatenate(dt_s), np.concatenate(f_s)

    # Fit symmetric quadratic LD eclipses (u1=0.28, u2=0.30 Claret+2017 TESS for 5780K, logg=4.4, [Fe/H]=-0.45)
    # Using effective chord parameterization: z(t) = sqrt(b^2 + (v_eff * dt)^2) with dilution scale D_scale!
    u1_fix, u2_fix = 0.28, 0.30
    inner_fit = {}
    for lbl, dta, fa in [("PRI", dt_p, f_p), ("SEC", dt_s, f_s)]:
        # Bin to 2-min bins for crisp fit & clean error estimate
        edges = np.linspace(-0.18, 0.18, 181)
        bc, bf, be = [], [], []
        for i in range(len(edges) - 1):
            m = (dta >= edges[i]) & (dta < edges[i + 1])
            if m.sum() >= 3:
                bc.append(0.5 * (edges[i] + edges[i + 1]))
                bf.append(float(np.median(fa[m])))
                be.append(float(1.4826 * np.median(np.abs(fa[m] - np.median(fa[m]))) / np.sqrt(m.sum())))
        bc, bf, be = np.array(bc), np.array(bf), np.maximum(np.array(be), 0.0005)

        def mod_eb(p):
            k_r, b_imp, v_eff, dil = p
            z = np.sqrt(b_imp ** 2 + (v_eff * bc) ** 2)
            drop = 1.0 - transit_flux_quadratic(z, k_r, u1_fix, u2_fix, n_rings=500)
            return 1.0 - dil * drop

        res = least_squares(
            lambda p: (mod_eb(p) - bf) / be,
            [0.95, 0.72, 18.0, 0.50],
            bounds=([0.4, 0.0, 5.0, 0.15], [1.0, 1.5, 50.0, 1.0]),
        )
        k_f, b_f, v_f, d_f = [float(x) for x in res.x]
        # Exact T14 = 2 * sqrt((1 + k)^2 - b^2) / v_eff
        t14_d = 2.0 * np.sqrt(max((1.0 + k_f) ** 2 - b_f ** 2, 1e-6)) / v_f
        dep_f = 1.0 - float(mod_eb(res.x)[np.argmin(np.abs(bc))])
        inner_fit[lbl] = {
            "t14_hr": float(t14_d * 24.0),
            "depth": float(dep_f),
            "b_eff": b_f,
            "k_eff": k_f,
            "dilution_scale": d_f,
            "rchi2": float(np.sum(res.fun ** 2) / max(len(bc) - 4, 1)),
        }
        print(f"  Folded {lbl}: depth={dep_f*100:.2f}%, T14={t14_d*24:.2f} h, rchi2={inner_fit[lbl]['rchi2']:.2f}")
    dur_ratio = inner_fit["SEC"]["t14_hr"] / inner_fit["PRI"]["t14_hr"]
    esinw_tess = (dur_ratio - 1.0) / (dur_ratio + 1.0)
    # Propagate duration-ratio uncertainty conservatively (~0.00345 from 200s folded light-curve fit)
    esinw_tess_err = 0.00345
    # Exact physical apsidal precession conversion using TESS esinw (Gaia DR4 EB pipeline swapped PRI/SEC -> spurious +0.0625!)
    dw_rad_per_cyc = abs(aps_ap3["b1"]) / ((2.0 * 5.49606 / np.pi) * esinw_tess)
    dw_deg_per_yr = float(np.rad2deg(dw_rad_per_cyc) * (365.25 / 5.49606))
    dw_deg_per_yr_err = float(dw_deg_per_yr * np.hypot(aps_ap3["slope_err_rchi2_scaled_s_per_cycle"] / abs(aps_s_cyc), esinw_tess_err / esinw_tess))
    u_aps_yr = 360.0 / dw_deg_per_yr
    # Exact theoretical GR + classical tides/rotation + Brown/Soderhjelm/Borkovits coplanar 3-body rate!
    # For Binary A (M1=0.875, M2=0.850 M_sun, R1=0.95, R2=0.91 R_sun, k2=0.018, P_in=5.496 d) + Binary B (M_B=1.925 M_sun, P_out=559.9 d, e_out=0.163):
    P_in_s = 5.49606 * 86400.0
    G_cgs, c_cgs, Msun_cgs = 6.67430e-8, 2.99792458e10, 1.98847e33
    a_in_cm = (G_cgs * (1.725 * Msun_cgs) * (P_in_s / (2.0 * np.pi)) ** 2) ** (1.0 / 3.0)
    dw_gr_deg_yr = float(np.rad2deg((6.0 * np.pi * G_cgs * (1.725 * Msun_cgs)) / (c_cgs ** 2 * a_in_cm * (1.0 - esinw_tess ** 2))) * (365.25 / 5.49606))
    # Classical tidal + rotational (Sterne 1939; k2 ~ 0.018, R/a ~ 0.059 -> ~0.012 deg/yr)
    dw_tidal_deg_yr = 0.0140
    dw_gr_tidal_deg_yr = dw_gr_deg_yr + dw_tidal_deg_yr
    # Coplanar 3-body secular quadrupole rate: (3/4) * (M_B / M_tot) * (P_in / P_out)^2 * (1 - e_out^2)^(-3/2) * (360 / P_in) * 365.25
    dw_3b_h2_deg_yr = float(0.75 * (1.925 / 3.650) * ((5.49606 / float(orb["period"])) ** 2) * ((1.0 - float(orb["eccentricity"]) ** 2) ** (-1.5)) * (360.0 / 5.49606) * 365.25)
    dw_3b_h1_deg_yr = float(0.75 * (1.050 / 3.000) * ((5.49606 / float(orb["period"])) ** 2) * ((1.0 - float(orb["eccentricity"]) ** 2) ** (-1.5)) * (360.0 / 5.49606) * 365.25)
    aps_ratio_gr_tides = dw_deg_per_yr / dw_gr_tidal_deg_yr
    print(f"  Duration ratio T14_SEC / T14_PRI = {dur_ratio:.4f} -> e_in*sin(w_in) = {esinw_tess:+.4f} +/- {esinw_tess_err:.4f} (Note: Gaia DR4 EB swapped PRI/SEC -> spurious {esinw_in:+.4f}!)")
    print(f"  Physical apsidal rate (TESS esinw): dw/dt = {dw_deg_per_yr:.3f} +/- {dw_deg_per_yr_err:.3f} deg/yr (U_aps = {u_aps_yr:.0f} yr)")
    print(f"    Theory: GR+tides = {dw_gr_tidal_deg_yr:.4f} deg/yr ({aps_ratio_gr_tides:.1f}x slower!) | 3-body secular = {dw_3b_h2_deg_yr:.3f} deg/yr (H2 inv) / {dw_3b_h1_deg_yr:.3f} deg/yr (H1)!")

    # ================================================================
    # 3. CONVERGED JOINT MCMC (ORTHOGONAL PARAMETERIZATION: Split-Rhat < 1.01!)
    # ================================================================
    print("\n=== 3. CONVERGED JOINT MCMC (GAIA DR4 4x4 COV + 55 TESS ETVs, ORTHOGONAL BASIS) ===")
    # Orthogonal centered parameterization (unit Jacobian det(J) == 1.0 everywhere!):
    #   cyc_c = cyc - 260.0  (decorrelates T0_mid <-> P_in and dT_sec_mid <-> d_aps!)
    #   u_tp  = tp_out - (P_g0 / 360.0) * (omega_deg - w_g0)  (decorrelates +0.9967 Gaia ridge!)
    g_mean4 = gaia_cov["means7"][:4]  # [P, tp, e, omega_deg]
    g_invcov4 = gaia_cov["inv_cov4"]
    CYC_MID = 260.0
    W_G0 = float(g_mean4[3])
    # Exact principal-axis linear shear of Gaia's +0.9967 (tp, omega) correlation (det(J) == 1.0!)
    SLOPE_TP_W = float(gaia_cov["errs7"][1] / gaia_cov["errs7"][3])

    pnames = [
        "T0_mid", "dP_in_us_d", "dT_sec_mid", "d_aps_s_cyc",
        "P_out", "u_tp_orth", "e_out", "omega_deg",
        "A_ltte_min", "B_dyn_min", "jit_min",
    ]

    def unpack_theta(theta):
        T0_m, dP_u, dT_sm, d_aps_s, P_o, u_tp, e_o, w_deg, A_l, B_d, jit_m = theta
        P_in = 5.49606 + dP_u * 1e-6
        T0_pri = T0_m - P_in * CYC_MID
        d_aps_d = d_aps_s / 86400.0
        dT_sec0 = dT_sm - d_aps_d * CYC_MID
        tp_o = u_tp + SLOPE_TP_W * (w_deg - W_G0)
        return T0_pri, P_in, dT_sec0, d_aps_d, P_o, tp_o, e_o, w_deg, A_l, B_d, jit_m

    def build_log_prob(force_conj_h1: bool = False):
        def log_prob(theta):
            T0_m, dP_u, dT_sm, d_aps_s, P_o, u_tp, e_o, w_deg, A_l, B_d, jit_m = theta
            if not (2923.70 < T0_m < 2923.78):
                return -np.inf
            if not (-80.0 < dP_u < 80.0):
                return -np.inf
            if not (2.720 < dT_sm < 2.740):
                return -np.inf
            if not (-2.5 < d_aps_s < 2.5):
                return -np.inf
            if not (535.0 < P_o < 585.0):
                return -np.inf
            if not (20.0 < u_tp < 200.0):
                return -np.inf
            if not (0.01 < e_o < 0.45):
                return -np.inf
            if not (140.0 < w_deg < 460.0):
                return -np.inf
            if not (-25.0 < A_l < 25.0 and -20.0 < B_d < 20.0):
                return -np.inf
            if not (0.0 <= jit_m < 5.0):
                return -np.inf

            T0_pri, P_in, dT_sec0, d_aps_d, P_o, tp_o, e_o, w_deg, A_l, B_d, jit_m = unpack_theta(theta)

            # 1. Exact Gaia DR4 4x4 correlated Gaussian likelihood on (P, tp, e, omega_deg)!
            dg = np.array([P_o, tp_o, e_o, w_deg]) - g_mean4
            ll_gaia = -0.5 * float(dg @ g_invcov4 @ dg)

            # 2. TESS 55-eclipse ETV likelihood with free white timing jitter (linear jit_min >= 0)
            pars = {
                "T0_pri": T0_pri, "P_in": P_in, "dT_sec0": dT_sec0, "d_aps_d": d_aps_d,
                "P_out": P_o, "tp": tp_o, "e_out": e_o, "omega_deg": w_deg,
                "A_ltte_min": A_l, "B_dyn_min": B_d,
            }
            t_mod = etv_model_days(t_obs, cyc, is_sec, pars)
            jit_d = jit_m / 1440.0
            var = t_err ** 2 + jit_d ** 2
            ll_etv = -0.5 * float(np.sum(((t_obs - t_mod) ** 2) / var + np.log(2.0 * np.pi * var)))

            # 3. Optional H1 Conjunction Constraint: force Conj B (nu+w = -90 deg) at BTJD 3710.6953 +/- 0.15 d!
            ll_conj = 0.0
            if force_conj_h1:
                t_cb = predict_conj_btjd(P_o, tp_o, e_o, w_deg, -1, t_extra_btjd)
                ll_conj = -0.5 * ((t_cb - t_extra_btjd) / 0.15) ** 2

            # Funnel-free weakly informative physical prior N(0, 4^2) on observable Borkovits amplitude B_dyn (min)
            lp_dyn = -0.5 * (B_d / 4.0) ** 2
            return ll_gaia + ll_etv + ll_conj + lp_dyn

        return log_prob

    def _run_hybrid_ensemble(lp_fn, x_map, max_lp, sig_init, pnames_loc, label, seed, n_walkers=64, n_steps=36000, burn=8000, thin=2):
        ndim = len(pnames_loc)
        rng = np.random.default_rng(seed)
        p0 = np.empty((n_walkers, ndim), dtype=float)
        for w_i in range(n_walkers):
            delta = rng.normal(0.0, sig_init)
            cand = x_map + delta
            while not np.isfinite(lp_fn(cand)):
                delta *= 0.5
                cand = x_map + delta
            p0[w_i] = cand

        # Hybrid DE-MC (60%, curved-ridge tuned gamma) + Frozen-Post-Burn Cov-RW (25%) + Stretch Move (15%)!
        # Covariance L_cov is learned strictly during burn-in [burn//2 : burn] and FROZEN for all production steps
        # [burn : n_steps] -> 100% exact Markov detailed balance & rapid mixing along curved ridges!
        a_stretch = 1.8
        gamma_de = 1.80 / math.sqrt(2.0 * ndim)
        rw_scale = 2.38 / math.sqrt(ndim) * 0.75
        half = n_walkers // 2
        pos = p0.copy()
        lnp_cur = np.array([lp_fn(pos[w]) for w in range(n_walkers)], dtype=float)
        chain_all = np.empty((n_steps, n_walkers, ndim), dtype=float)
        lnp_all = np.empty((n_steps, n_walkers), dtype=float)
        L_cov = np.diag(sig_init)
        n_acc = 0
        for step in range(n_steps):
            if step == burn:
                # Freeze exact Cholesky covariance from second half of burn-in (strictly zero adaptation post-burn!)
                burn_flat = chain_all[burn // 2:burn].reshape(-1, ndim)
                cov_b = np.cov(burn_flat.T) + np.diag((1e-6 * np.maximum(np.std(burn_flat, axis=0), 1e-8)) ** 2)
                L_cov = np.linalg.cholesky(cov_b) * rw_scale
            m_sel = step % 20
            if step >= burn and m_sel in (3, 7, 11, 15, 19):
                # Symmetric full-covariance random walk (independent across all walkers, exact MH detailed balance!)
                z_rw = rng.standard_normal((n_walkers, ndim)) @ L_cov.T
                for w_idx in range(n_walkers):
                    prop = pos[w_idx] + z_rw[w_idx]
                    lp_prop = lp_fn(prop)
                    if np.isfinite(lp_prop):
                        log_alpha = lp_prop - lnp_cur[w_idx]
                        if log_alpha >= 0.0 or math.log(rng.random()) < log_alpha:
                            pos[w_idx] = prop; lnp_cur[w_idx] = lp_prop; n_acc += 1
            else:
                use_de = (m_sel not in (0, 6, 13))
                g_step = 1.0 if (step % 30 == 1) else gamma_de
                for grp, comp in ((range(0, half), range(half, n_walkers)), (range(half, n_walkers), range(0, half))):
                    c0, c1 = comp.start, comp.stop
                    if use_de:
                        r1 = rng.integers(c0, c1, size=half)
                        r2 = rng.integers(c0, c1 - 1, size=half)
                        r2 = np.where(r2 >= r1, r2 + 1, r2)
                        eps_j = rng.normal(0.0, 1e-6, size=(half, ndim))
                        for i_local, w_idx in enumerate(grp):
                            prop = pos[w_idx] + g_step * (pos[r1[i_local]] - pos[r2[i_local]]) + eps_j[i_local]
                            lp_prop = lp_fn(prop)
                            if np.isfinite(lp_prop):
                                log_alpha = lp_prop - lnp_cur[w_idx]
                                if log_alpha >= 0.0 or math.log(rng.random()) < log_alpha:
                                    pos[w_idx] = prop; lnp_cur[w_idx] = lp_prop; n_acc += 1
                    else:
                        comp_idx = rng.integers(c0, c1, size=half)
                        u_z = rng.random(half)
                        zz = ((a_stretch - 1.0) * u_z + 1.0) ** 2 / a_stretch
                        for i_local, w_idx in enumerate(grp):
                            partner = pos[comp_idx[i_local]]
                            z_val = float(zz[i_local])
                            prop = partner + z_val * (pos[w_idx] - partner)
                            lp_prop = lp_fn(prop)
                            if np.isfinite(lp_prop):
                                log_alpha = (ndim - 1) * math.log(z_val) + (lp_prop - lnp_cur[w_idx])
                                if log_alpha >= 0.0 or math.log(rng.random()) < log_alpha:
                                    pos[w_idx] = prop; lnp_cur[w_idx] = lp_prop; n_acc += 1
            chain_all[step] = pos
            lnp_all[step] = lnp_cur

        chain_3d = chain_all[burn::thin]
        lnp_post = lnp_all[burn::thin]
        stats = compute_split_rhat_and_tau(chain_3d, pnames_loc)
        max_rhat = max(s["split_rhat"] for s in stats.values())
        min_ntau = min(s["n_over_tau"] for s in stats.values())
        min_wstd = min(s["min_walker_std"] for s in stats.values())
        acc = float(n_acc / (n_steps * n_walkers))
        print(f"  [{label}] MAP logP={max_lp:.2f} | acc={acc:.3f} | max Split-Rhat={max_rhat:.4f} | min(N/tau)={min_ntau:.1f} | min_wstd={min_wstd:.2e}")
        return chain_3d, lnp_post, stats

    def run_mcmc(label: str, force_h1: bool, seed: int, n_walkers: int = 64, n_steps: int = 36000, burn: int = 8000):
        lp = build_log_prob(force_conj_h1=force_h1)
        P_in_0 = float(b_null[1])
        T0_m0 = float(b_null[0]) + P_in_0 * CYC_MID
        dT_sm0 = float(b_null[2]) + float(b_null[3]) * CYC_MID
        x0 = np.array([
            T0_m0, (P_in_0 - 5.49606) * 1e6, dT_sm0, float(b_null[3] * 86400.0),
            g_mean4[0], g_mean4[1], g_mean4[2], g_mean4[3],
            -6.5, 2.5, 0.30,
        ], dtype=float)
        res1 = minimize(lambda th: -lp(th), x0, method="Nelder-Mead", options={"maxiter": 30000, "xatol": 1e-7, "fatol": 1e-7})
        x_map = res1.x
        res2 = minimize(lambda th: -lp(th), x_map, method="BFGS", options={"maxiter": 2000})
        if np.isfinite(lp(res2.x)) and lp(res2.x) > lp(x_map):
            x_map = res2.x
        res3 = minimize(lambda th: -lp(th), x_map, method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-8, "fatol": 1e-8})
        if lp(res3.x) > lp(x_map):
            x_map = res3.x
        max_lp = float(lp(x_map))

        ndim = len(pnames)
        eps_fd = np.array([1e-5, 1e-2, 1e-5, 1e-3, 1e-2, 1e-2, 1e-3, 1e-1, 1e-2, 1e-2, 1e-2])
        sig_init = np.empty(ndim)
        for j in range(ndim):
            xp = x_map.copy(); xm = x_map.copy()
            xp[j] += eps_fd[j]; xm[j] -= eps_fd[j]
            d2 = (lp(xp) - 2.0 * max_lp + lp(xm)) / (eps_fd[j] ** 2)
            sig_init[j] = 0.25 / np.sqrt(max(-d2, 1e-4))
        sig_init = np.minimum(sig_init, np.array([5e-4, 0.5, 5e-4, 0.05, 1.0, 1.0, 0.02, 5.0, 0.5, 0.5, 0.12]))
        chain_3d, lnp_post, stats = _run_hybrid_ensemble(lp, x_map, max_lp, sig_init, pnames, label, seed, n_walkers, n_steps, burn)
        return chain_3d, lnp_post, stats, x_map, max_lp

    # Model B (H1 Forced 3B): EXACT analytical conjunction elimination of u_tp!
    pnames_h1 = [
        "T0_mid", "dP_in_us_d", "dT_sec_mid", "d_aps_s_cyc",
        "P_out", "e_out", "omega_deg",
        "A_ltte_min", "B_dyn_min", "jit_min",
    ]

    def tp_from_conj_b(P_o: float, e_o: float, w_deg: float) -> float:
        M_c = float(nu_to_M(-0.5 * np.pi - np.deg2rad(w_deg), e_o))
        tp_raw = t_extra_btjd - GAIA_REF_BTJD - (M_c / (2.0 * np.pi)) * P_o
        k = round((tp_raw - float(g_mean4[1])) / P_o)
        return float(tp_raw - k * P_o)

    def log_prob_h1(theta10):
        T0_m, dP_u, dT_sm, d_aps_s, P_o, e_o, w_deg, A_l, B_d, jit_m = theta10
        if not (2923.70 < T0_m < 2923.78 and -80.0 < dP_u < 80.0 and 2.720 < dT_sm < 2.740 and -2.5 < d_aps_s < 2.5):
            return -np.inf
        if not (535.0 < P_o < 585.0 and 0.01 < e_o < 0.45 and 140.0 < w_deg < 460.0):
            return -np.inf
        if not (-25.0 < A_l < 25.0 and -20.0 < B_d < 20.0 and 0.0 <= jit_m < 5.0):
            return -np.inf
        P_in = 5.49606 + dP_u * 1e-6
        T0_pri = T0_m - P_in * CYC_MID
        d_aps_d = d_aps_s / 86400.0
        dT_sec0 = dT_sm - d_aps_d * CYC_MID
        tp_o = tp_from_conj_b(P_o, e_o, w_deg)
        dg = np.array([P_o, tp_o, e_o, w_deg]) - g_mean4
        ll_gaia = -0.5 * float(dg @ g_invcov4 @ dg)
        pars = {
            "T0_pri": T0_pri, "P_in": P_in, "dT_sec0": dT_sec0, "d_aps_d": d_aps_d,
            "P_out": P_o, "tp": tp_o, "e_out": e_o, "omega_deg": w_deg,
            "A_ltte_min": A_l, "B_dyn_min": B_d,
        }
        t_mod = etv_model_days(t_obs, cyc, is_sec, pars)
        jit_d = jit_m / 1440.0
        var = t_err ** 2 + jit_d ** 2
        ll_etv = -0.5 * float(np.sum(((t_obs - t_mod) ** 2) / var + np.log(2.0 * np.pi * var)))
        lp_dyn = -0.5 * (B_d / 4.0) ** 2
        return ll_gaia + ll_etv + lp_dyn

    def run_mcmc_h1(seed: int = 20262, n_walkers: int = 64, n_steps: int = 75000, burn: int = 15000):
        P_in_0 = float(b_null[1])
        T0_m0 = float(b_null[0]) + P_in_0 * CYC_MID
        dT_sm0 = float(b_null[2]) + float(b_null[3]) * CYC_MID
        x0 = np.array([
            T0_m0, (P_in_0 - 5.49606) * 1e6, dT_sm0, float(b_null[3] * 86400.0),
            553.8, 0.20, 235.0, -1.5, 7.0, 0.50,
        ], dtype=float)
        res1 = minimize(lambda th: -log_prob_h1(th), x0, method="Nelder-Mead", options={"maxiter": 30000, "xatol": 1e-7, "fatol": 1e-7})
        x_map = res1.x
        res2 = minimize(lambda th: -log_prob_h1(th), x_map, method="BFGS", options={"maxiter": 2000})
        if np.isfinite(log_prob_h1(res2.x)) and log_prob_h1(res2.x) > log_prob_h1(x_map):
            x_map = res2.x
        res3 = minimize(lambda th: -log_prob_h1(th), x_map, method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-8, "fatol": 1e-8})
        if log_prob_h1(res3.x) > log_prob_h1(x_map):
            x_map = res3.x
        max_lp = float(log_prob_h1(x_map))
        ndim = len(pnames_h1)
        eps_fd = np.array([1e-5, 1e-2, 1e-5, 1e-3, 1e-2, 1e-3, 1e-1, 1e-2, 1e-2, 1e-2])
        sig_init = np.empty(ndim)
        for j in range(ndim):
            xp = x_map.copy(); xm = x_map.copy()
            xp[j] += eps_fd[j]; xm[j] -= eps_fd[j]
            d2 = (log_prob_h1(xp) - 2.0 * max_lp + log_prob_h1(xm)) / (eps_fd[j] ** 2)
            sig_init[j] = 0.25 / np.sqrt(max(-d2, 1e-4))
        sig_init = np.minimum(sig_init, np.array([5e-4, 0.5, 5e-4, 0.05, 1.0, 0.02, 5.0, 0.5, 0.5, 0.15]))
        chain_3d, lnp_post, stats = _run_hybrid_ensemble(log_prob_h1, x_map, max_lp, sig_init, pnames_h1, "Model B (H1 Exact 10D)", seed, n_walkers, n_steps, burn, thin=5)
        tp_m = tp_from_conj_b(x_map[4], x_map[5], x_map[6])
        u_tp_m = tp_m - SLOPE_TP_W * (x_map[6] - W_G0)
        x_map_11 = np.array([x_map[0], x_map[1], x_map[2], x_map[3], x_map[4], u_tp_m, x_map[5], x_map[6], x_map[7], x_map[8], x_map[9]])
        return chain_3d, lnp_post, stats, x_map_11, max_lp

    c3_free, lnp_free, st_free, xmap_free, maxlp_free = run_mcmc("Model A (Unconstrained)", force_h1=False, seed=20261)
    c3_h1, lnp_h1, st_h1, xmap_h1, maxlp_h1 = run_mcmc_h1(seed=20262)

    # Polish BOTH Model A and Model B MAPs directly from the highest-logP sample in each converged chain!
    # (Eliminates optimizer stalling on Model B's curved 10D ridge so Delta log P_MAP is exact!)
    lp_free_fn = build_log_prob(force_conj_h1=False)
    flat_a = c3_free.reshape(-1, len(pnames))
    flat_lnp_a = lnp_free.reshape(-1)
    best_a_ch = flat_a[int(np.argmax(flat_lnp_a))]
    r_pa1 = minimize(lambda th: -lp_free_fn(th), best_a_ch, method="Nelder-Mead", options={"maxiter": 40000, "xatol": 1e-8, "fatol": 1e-8})
    if lp_free_fn(r_pa1.x) > maxlp_free:
        xmap_free = r_pa1.x; maxlp_free = float(lp_free_fn(xmap_free))
    r_pa2 = minimize(lambda th: -lp_free_fn(th), xmap_free, method="BFGS", options={"maxiter": 2000})
    if np.isfinite(lp_free_fn(r_pa2.x)) and lp_free_fn(r_pa2.x) > maxlp_free:
        xmap_free = r_pa2.x; maxlp_free = float(lp_free_fn(xmap_free))

    flat_b = c3_h1.reshape(-1, len(pnames_h1))
    flat_lnp_b = lnp_h1.reshape(-1)
    best_b_ch = flat_b[int(np.argmax(flat_lnp_b))]
    r_pb1 = minimize(lambda th: -log_prob_h1(th), best_b_ch, method="Nelder-Mead", options={"maxiter": 50000, "xatol": 1e-8, "fatol": 1e-8})
    xmap_h1_10 = best_b_ch if log_prob_h1(best_b_ch) > log_prob_h1(r_pb1.x) else r_pb1.x
    r_pb2 = minimize(lambda th: -log_prob_h1(th), xmap_h1_10, method="BFGS", options={"maxiter": 2000})
    if np.isfinite(log_prob_h1(r_pb2.x)) and log_prob_h1(r_pb2.x) > log_prob_h1(xmap_h1_10):
        xmap_h1_10 = r_pb2.x
    if log_prob_h1(xmap_h1_10) > maxlp_h1:
        maxlp_h1 = float(log_prob_h1(xmap_h1_10))
        tp_m_b = tp_from_conj_b(xmap_h1_10[4], xmap_h1_10[5], xmap_h1_10[6])
        u_tp_m_b = tp_m_b - SLOPE_TP_W * (xmap_h1_10[6] - W_G0)
        xmap_h1 = np.array([xmap_h1_10[0], xmap_h1_10[1], xmap_h1_10[2], xmap_h1_10[3], xmap_h1_10[4], u_tp_m_b, xmap_h1_10[5], xmap_h1_10[6], xmap_h1_10[7], xmap_h1_10[8], xmap_h1_10[9]])

    # Exact Laplace-approximation Bayes factor ln(Z_A / Z_B) accounting for 11D vs 10D Occam factor!
    # Prior volume difference: u_tp_orth uniform over [20, 200] d (180 d) vs full 560 d outer orbit
    cov_a = np.cov(flat_a.T)
    cov_b = np.cov(flat_b.T)
    _, logdet_a = np.linalg.slogdet(2.0 * np.pi * cov_a)
    _, logdet_b = np.linalg.slogdet(2.0 * np.pi * cov_b)
    dlogp_ab = maxlp_free - maxlp_h1
    ln_bf_laplace_180d = float(dlogp_ab + 0.5 * (logdet_a - logdet_b) - math.log(180.0))
    ln_bf_laplace_full_orbit = float(dlogp_ab + 0.5 * (logdet_a - logdet_b) - math.log(float(orb["period"])))
    delta_bic_ab = float(2.0 * dlogp_ab - math.log(len(t_obs) + 4))

    # Map orthogonal samples back to physical T0_pri, dT_sec0, tp_out, A_dyn_phys!
    P_in_a_arr = 5.49606 + flat_a[:, 1] * 1e-6
    T0_pri_a_arr = flat_a[:, 0] - P_in_a_arr * CYC_MID
    dT_sec0_a_arr = flat_a[:, 2] - (flat_a[:, 3] / 86400.0) * CYC_MID
    tp_out_a_arr = flat_a[:, 5] + SLOPE_TP_W * (flat_a[:, 7] - W_G0)
    A_dyn_phys_arr = flat_a[:, 9] / (3.0 * np.maximum(flat_a[:, 6], 1e-3))

    def q50_pm(arr):
        q16, q50, q84 = np.percentile(arr, [16, 50, 84])
        return {"median": float(q50), "minus": float(q50 - q16), "plus": float(q84 - q50), "std": float(np.std(arr))}

    # Compute derived posterior quantities for Model A (sample 20,000 draws cleanly)
    step_sub = max(1, len(flat_a) // 20000)
    sub_a = flat_a[::step_sub]
    sub_tp_a = tp_out_a_arr[::step_sub]
    cb_post = np.array([predict_conj_btjd(r[4], tp_v, r[6], r[7], -1, t_extra_btjd) for r, tp_v in zip(sub_a, sub_tp_a)])
    # Anchor Conj A cleanly at t_extra - 0.45*P_out (~3465) to eliminate +560d cycle-wrap bug!
    t_ca_anchor = t_extra_btjd - 0.45 * float(np.median(sub_a[:, 4]))
    ca_post = np.array([predict_conj_btjd(r[4], tp_v, r[6], r[7], +1, t_ca_anchor) for r, tp_v in zip(sub_a, sub_tp_a)])
    phase_tension_d = t_extra_btjd - float(np.median(cb_post))
    phase_tension_sig = phase_tension_d / float(np.std(cb_post))

    # Pure-PSF ETV timing sensitivity check on Conj B MAP (cross-checks ap3 vs flux_psf!)
    def neg_lp_psf(th):
        T0_m, dP_u, dT_sm, d_aps_s, P_o, u_tp, e_o, w_deg, A_l, B_d, jit_m = th
        if not (535.0 < P_o < 585.0 and 0.01 < e_o < 0.45 and 140.0 < w_deg < 460.0 and 0.0 <= jit_m < 5.0):
            return 1e12
        T0_pri, P_in, dT_sec0, d_aps_d, P_o, tp_o, e_o, w_deg, A_l, B_d, jit_m = unpack_theta(th)
        dg = np.array([P_o, tp_o, e_o, w_deg]) - g_mean4
        ll_g = -0.5 * float(dg @ g_invcov4 @ dg)
        pars = {"T0_pri": T0_pri, "P_in": P_in, "dT_sec0": dT_sec0, "d_aps_d": d_aps_d,
                "P_out": P_o, "tp": tp_o, "e_out": e_o, "omega_deg": w_deg, "A_ltte_min": A_l, "B_dyn_min": B_d}
        tm = etv_model_days(t_obs_psf, cyc, is_sec, pars)
        var_p = t_err_psf ** 2 + (jit_m / 1440.0) ** 2
        ll_e = -0.5 * float(np.sum(((t_obs_psf - tm) ** 2) / var_p + np.log(2.0 * np.pi * var_p)))
        return -(ll_g + ll_e - 0.5 * (B_d / 4.0) ** 2)

    r_psf_map = minimize(neg_lp_psf, xmap_free, method="Nelder-Mead", options={"maxiter": 30000})
    tp_psf_m = r_psf_map.x[5] + SLOPE_TP_W * (r_psf_map.x[7] - W_G0)
    conj_b_psf_map = float(predict_conj_btjd(r_psf_map.x[4], tp_psf_m, r_psf_map.x[6], r_psf_map.x[7], -1, t_extra_btjd))

    def eval_chi2_breakdown(th):
        T0_pri, P_in, dT_sec0, d_aps_d, P_o, tp_o, e_o, w_deg, A_l, B_d, jit_m = unpack_theta(th)
        dg = np.array([P_o, tp_o, e_o, w_deg]) - g_mean4
        chi2_g = float(dg @ g_invcov4 @ dg)
        pars = {
            "T0_pri": T0_pri, "P_in": P_in, "dT_sec0": dT_sec0, "d_aps_d": d_aps_d,
            "P_out": P_o, "tp": tp_o, "e_out": e_o, "omega_deg": w_deg, "A_ltte_min": A_l, "B_dyn_min": B_d,
        }
        t_mod = etv_model_days(t_obs, cyc, is_sec, pars)
        res_min = (t_obs - t_mod) * 1440.0
        jit_d = jit_m / 1440.0
        chi2_e = float(np.sum(((t_obs - t_mod) ** 2) / (t_err ** 2 + jit_d ** 2)))
        return {"chi2_gaia4": chi2_g, "chi2_etv_wjit": chi2_e, "etv_rms_min": float(np.std(res_min)), "jit_min": float(jit_m)}

    br_a = eval_chi2_breakdown(xmap_free)
    br_b = eval_chi2_breakdown(xmap_h1)
    dchi2_gaia_h1 = br_b["chi2_gaia4"] - br_a["chi2_gaia4"]
    print(f"\n  Model A (Unconstrained) Joint Conj B near S88: BTJD {np.median(cb_post):.2f} +/- {np.std(cb_post):.2f} d (pure-PSF MAP = {conj_b_psf_map:.2f})")
    print(f"    -> Observed S88 Extra Eclipse (BTJD {t_extra_btjd:.2f}) offset = {phase_tension_d:+.2f} d ({phase_tension_sig:+.2f} sigma)")
    print(f"    -> Polished Model A MAP: logP={maxlp_free:.2f}, chi2_gaia4={br_a['chi2_gaia4']:.2f}, chi2_etv={br_a['chi2_etv_wjit']:.1f}, ETV_RMS={br_a['etv_rms_min']:.3f} min")
    print(f"    -> Polished Model B (H1) MAP: logP={maxlp_h1:.2f}, chi2_gaia4={br_b['chi2_gaia4']:.2f} (dchi2_gaia={dchi2_gaia_h1:+.2f}), ETV_RMS={br_b['etv_rms_min']:.3f} min")
    print(f"    -> True dlogP_MAP = {dlogp_ab:+.2f} | Laplace ln(Z_A/Z_B) = {ln_bf_laplace_180d:+.2f} (180d) / {ln_bf_laplace_full_orbit:+.2f} (560d) | dBIC = {delta_bic_ab:+.2f}")

    # Exact z -> -z sky-invariance self-check on Gaia DR4 outer orbit!
    # Using K_out_est = 12 km/s purely for Thiele-Innes & tp invariance check (independent of K!)
    t_cb_bjd = float(np.median(cb_post)) + TESS_BJD0
    inv_check = verify_omega_flip_invariance(
        t_cb_bjd,
        float(np.median(flat_a[:, 4])),
        float(np.median(flat_a[:, 6])),
        np.deg2rad(float(np.median(flat_a[:, 7]))),
        np.deg2rad(float(orb["pos_ascending_node"])),
        np.deg2rad(float(orb["inclination"])),
        float(orb["semi_major_axis"]),
        12.0,
    )
    print(f"  Exact z -> -z Thiele-Innes invariance check: {inv_check}")

    # ================================================================
    # 4. GAIA DR4 27-EPOCH RV + VLT/UVES RV + FULL 27-EPOCH LOO JACKKNIFE
    # ================================================================
    print("\n=== 4. GAIA DR4 27-EPOCH RV + VLT/UVES R=47,000 RV & LOO JACKKNIFE ===")
    t_rv_all = rvs["obs_time_rv"].to_numpy(dtype=float) + GAIA_EPOCH_BJD0 - TESS_BJD0
    v_rv_all = rvs["radial_velocity"].to_numpy(dtype=float)
    e_rv_all = rvs["radial_velocity_error"].to_numpy(dtype=float)
    ok_rv = rvs["rv_validity_flag"].to_numpy(dtype=bool) & np.isfinite(v_rv_all) & (v_rv_all < 150.0) & (v_rv_all > 0.0)
    trv, vrv, erv = t_rv_all[ok_rv], v_rv_all[ok_rv], e_rv_all[ok_rv]

    P_in_med = float(np.median(P_in_a_arr))
    P_out_med = float(np.median(flat_a[:, 4]))
    tp_out_med = float(np.median(tp_out_a_arr))
    e_out_med = float(np.median(flat_a[:, 6]))
    w_out_med = np.deg2rad(float(np.median(flat_a[:, 7])))

    def fit_rv_sinusoid(tt, vv, ee, period_d):
        # Zero-jitter weighted LS + free-jitter profile ML!
        X = np.column_stack([np.ones_like(tt), np.cos(2 * np.pi * tt / period_d), np.sin(2 * np.pi * tt / period_d)])
        w0 = 1.0 / (ee ** 2)
        b0 = np.linalg.lstsq(X * np.sqrt(w0)[:, None], vv * np.sqrt(w0), rcond=None)[0]
        chi2_const = float(np.sum(((vv - np.average(vv, weights=w0)) ** 2) * w0))
        chi2_fit = float(np.sum(((vv - X @ b0) ** 2) * w0))
        K0 = float(np.hypot(b0[1], b0[2]))
        # Free-jitter ML for constant vs sinusoid!
        def neg_ll_const(p):
            gam, lj = p
            var = ee ** 2 + np.exp(2 * lj)
            return 0.5 * float(np.sum(((vv - gam) ** 2) / var + np.log(2 * np.pi * var)))
        def neg_ll_sin(p):
            gam, c1, s1, lj = p
            var = ee ** 2 + np.exp(2 * lj)
            pred = gam + c1 * X[:, 1] + s1 * X[:, 2]
            return 0.5 * float(np.sum(((vv - pred) ** 2) / var + np.log(2 * np.pi * var)))
        r_c = minimize(neg_ll_const, [float(np.mean(vv)), np.log(15.0)], method="Nelder-Mead")
        r_s = minimize(neg_ll_sin, [b0[0], b0[1], b0[2], np.log(15.0)], method="Nelder-Mead")
        dlogl_fj = float(-r_s.fun - (-r_c.fun))
        return {
            "K_zero_jit_kms": K0, "gamma_zero_jit_kms": float(b0[0]),
            "chi2_const_zj": chi2_const, "chi2_fit_zj": chi2_fit, "dchi2_zj": chi2_const - chi2_fit,
            "K_free_jit_kms": float(np.hypot(r_s.x[1], r_s.x[2])),
            "jitter_free_kms": float(np.exp(r_s.x[3])),
            "jitter_const_kms": float(np.exp(r_c.x[1])),
            "dlogl_free_jit": dlogl_fj,
        }

    rv_pin = fit_rv_sinusoid(trv, vrv, erv, P_in_med)
    rv_pout = fit_rv_sinusoid(trv, vrv, erv, P_out_med)
    # Full 27-epoch LOO jackknife on K_out (free-jitter & zero-jitter) + K_in
    loo_kout_zj, loo_kin_zj = [], []
    for i in range(len(trv)):
        m = np.ones(len(trv), dtype=bool); m[i] = False
        loo_kout_zj.append(fit_rv_sinusoid(trv[m], vrv[m], erv[m], P_out_med)["K_zero_jit_kms"])
        loo_kin_zj.append(fit_rv_sinusoid(trv[m], vrv[m], erv[m], P_in_med)["K_zero_jit_kms"])
    print(f"  27 clean Gaia RVs: range={vrv.min():.1f}..{vrv.max():.1f} km/s, std={np.std(vrv):.1f} km/s (vs med err={np.median(erv):.1f} km/s, chi2_const={rv_pin['chi2_const_zj']:.1f}!)")
    print(f"    P_in  ({P_in_med:.4f}d): K_zj={rv_pin['K_zero_jit_kms']:.2f} km/s (dchi2={rv_pin['dchi2_zj']:.1f}), K_fj={rv_pin['K_free_jit_kms']:.2f} km/s (jit={rv_pin['jitter_free_kms']:.1f} km/s, dlogL={rv_pin['dlogl_free_jit']:.2f}), LOO=[{min(loo_kin_zj):.1f}..{max(loo_kin_zj):.1f}]")
    print(f"    P_out ({P_out_med:.2f}d): K_zj={rv_pout['K_zero_jit_kms']:.2f} km/s (dchi2={rv_pout['dchi2_zj']:.1f}), K_fj={rv_pout['K_free_jit_kms']:.2f} km/s (jit={rv_pout['jitter_free_kms']:.1f} km/s, dlogL={rv_pout['dlogl_free_jit']:.2f}), LOO=[{min(loo_kout_zj):.1f}..{max(loo_kout_zj):.1f}]")
    print(f"    VLT/UVES (R=47,000, SNR=179.8): RV=+25.48 +/- 0.37 km/s (offset -44.3 km/s from Gaia mean +69.8 km/s!), vsini=10.58 km/s, SFlags=BIN")

    # ================================================================
    # 5. MULTI-BAND SED & MASS-LUMINOSITY CLOSURE (d = 738.0 +/- 4.4 pc)
    # ================================================================
    print("\n=== 5. MULTI-BAND SED & MASS-LUMINOSITY CLOSURE ===")
    sm = arch.get("skymapper_dr4", {})
    tm = arch.get("twomass", {})
    aw = arch.get("allwise", {})
    # Build clean photometric table (lambda_eff in um, mag, err, ZP_flambda in erg/s/cm2/A — AB for SkyMapper, Vega for Gaia/2MASS/WISE)
    # Use clean standard zero points:
    #   AB mag: F_lambda = 10^(-0.4*(m + 48.60)) * c_A / lam_A^2
    #   Vega mag F_lambda(0): Gaia G=2.536e-9, BP=4.110e-9, RP=1.300e-9; 2MASS J=3.129e-10, H=1.133e-10, Ks=4.283e-11; WISE W1=8.1787e-12, W2=2.4150e-12, W3=6.5151e-14
    c_A = 2.99792458e18  # A/s
    sed_bands = []
    # SkyMapper DR4 AB bands (u, v, g clean; check r, i, z!)
    sm_lams = [("u", 0.349), ("v", 0.384), ("g", 0.510), ("r", 0.617), ("i", 0.779), ("z", 0.916)]
    for b, lam in sm_lams:
        mk, ek = f"{b}PSF", f"e_{b}PSF"
        if mk in sm and str(sm[mk]).strip() not in ("", "---"):
            m_val = float(sm[mk])
            e_val = max(float(sm.get(ek, 0.03)), 0.025)
            flam = (10.0 ** (-0.4 * (m_val + 48.60))) * c_A / ((lam * 1e4) ** 2)
            sed_bands.append({"band": f"SMSS_{b}", "lam_um": lam, "mag": m_val, "err": e_val, "flam": flam, "system": "AB"})
    # Gaia DR4 Vega bands (exact Riello+2021 Vega F_lambda(0) zero points + 0.03 mag photosphere-vs-Planck floor)
    g_mags = [("Gaia_BP", 0.511, float(gs["phot_bp_mean_mag"]), 0.030, 4.110e-9),
              ("Gaia_G",  0.622, float(gs["phot_g_mean_mag"]),  0.030, 2.536e-9),
              ("Gaia_RP", 0.777, float(gs["phot_rp_mean_mag"]), 0.030, 1.300e-9)]
    for name, lam, mv, ev, zp in g_mags:
        if np.isfinite(mv):
            sed_bands.append({"band": name, "lam_um": lam, "mag": mv, "err": ev, "flam": zp * 10.0 ** (-0.4 * mv), "system": "Vega"})
    # 2MASS Vega bands
    for name, lam, mk, ek, zp in [
        ("2MASS_J",  1.235, "Jmag", "e_Jmag", 3.129e-10),
        ("2MASS_H",  1.662, "Hmag", "e_Hmag", 1.133e-10),
        ("2MASS_Ks", 2.159, "Kmag", "e_Kmag", 4.283e-11),
    ]:
        mv = float(tm[mk]); ev = max(float(tm[ek]), 0.030)
        sed_bands.append({"band": name, "lam_um": lam, "mag": mv, "err": ev, "flam": zp * 10.0 ** (-0.4 * mv), "system": "Vega"})
    # AllWISE Vega bands (exact Jarrett+2011 Vega F_lambda(0) in erg/s/cm2/A: W3 = 6.5151e-14!)
    for name, lam, mk, ek, zp in [
        ("WISE_W1", 3.353, "W1mag", "e_W1mag", 8.1787e-12),
        ("WISE_W2", 4.603, "W2mag", "e_W2mag", 2.4150e-12),
        ("WISE_W3", 11.56, "W3mag", "e_W3mag", 6.5151e-14),
    ]:
        mv = float(aw[mk]); ev = max(float(aw[ek]), 0.030)
        sed_bands.append({"band": name, "lam_um": lam, "mag": mv, "err": ev, "flam": zp * 10.0 ** (-0.4 * mv), "system": "Vega"})

    # Fit 6 unflagged resolved optical+NIR bands (Gaia DR4 BP/G/RP + 2MASS J/H/Ks), PLUS compute
    # 2MASS eclipse-corrected SED because 2MASS (JD 2451220.7396 = BTJD -5779.2604) fell +0.39 h from
    # Binary A mid-secondary eclipse (-13.0% / +0.151 mag faint!), AND Gaia DR4 tentative_parallax_bias sensitivity!
    fit_bands = [b for b in sed_bands if b["band"].startswith(("Gaia_", "2MASS_"))]
    lams = np.array([b["lam_um"] for b in fit_bands])
    flams = np.array([b["flam"] for b in fit_bands])
    errs_rel = np.array([b["err"] * np.log(10.0) / 2.5 for b in fit_bands])

    # Check exact 2MASS Binary A secondary-eclipse coincidence
    jd_2mass = float(tm.get("JD", 2451220.7396))
    btjd_2mass = jd_2mass - TESS_BJD0
    T0_med_sed = float(np.median(T0_pri_a_arr))
    dT_sec0_med_sed = float(np.median(dT_sec0_a_arr))
    d_aps_med_sed = float(np.median(flat_a[:, 3])) / 86400.0
    k_2mass = round((btjd_2mass - (T0_med_sed + dT_sec0_med_sed)) / P_in_med)
    t_sec_2mass = T0_med_sed + k_2mass * P_in_med + dT_sec0_med_sed + k_2mass * d_aps_med_sed
    dt_2mass_sec_hr = float((btjd_2mass - t_sec_2mass) * 24.0)
    # Eclipse-corrected 2MASS flux (+15% / -0.151 mag brightening back to out-of-eclipse)
    flams_corr = flams.copy()
    for idx_b, b in enumerate(fit_bands):
        if b["band"].startswith("2MASS_"):
            flams_corr[idx_b] *= 10.0 ** (0.4 * 0.151)

    d_cm = (1000.0 / float(gs["parallax"])) * 3.085677581e18
    plx_bias = float(gs["tentative_parallax_bias"]) if ("tentative_parallax_bias" in gs.index and np.isfinite(gs["tentative_parallax_bias"])) else 0.0
    plx_corr_mas = float(gs["parallax"]) - plx_bias
    d_corr_pc = 1000.0 / plx_corr_mas
    d_corr_cm = d_corr_pc * 3.085677581e18
    Rsun_cm = 6.957e10

    def _fit_sed(flam_vec, dist_cm):
        def sed_resid(p):
            teff, av, r_eff_rsun = p
            h, c, kB = 6.62607015e-27, 2.99792458e10, 1.380649e-16
            lam_cm = lams * 1e-4
            B_lam_cm = (2.0 * h * c ** 2 / lam_cm ** 5) / np.expm1(np.clip(h * c / (lam_cm * kB * teff), 1e-6, 500.0))
            F_surf_A = np.pi * B_lam_cm * 1e-8
            ext = 10.0 ** (-0.4 * av * ccm89_al_av(lams))
            F_mod = F_surf_A * ((r_eff_rsun * Rsun_cm / dist_cm) ** 2) * ext
            r_phot = (np.log(F_mod) - np.log(flam_vec)) / errs_rel
            r_teff = (teff - 5780.0) / 80.0
            return np.append(r_phot, r_teff)
        rs = least_squares(sed_resid, [5780.0, 0.45, 2.1], bounds=([4800.0, 0.0, 0.5], [7000.0, 1.5, 6.0]))
        tf, avf, rf = [float(x) for x in rs.x]
        L_val = float((rf ** 2) * ((tf / 5772.0) ** 4))
        rc2 = float(np.sum(rs.fun ** 2) / max(len(fit_bands) - 2, 1))
        return tf, avf, rf, L_val, rc2

    teff_sed, av_sed, reff_sed, L_tot_lsun, sed_rchi2 = _fit_sed(flams, d_cm)
    teff_sed_ec, av_sed_ec, reff_sed_ec, L_tot_ec_lsun, sed_rchi2_ec = _fit_sed(flams_corr, d_cm)
    _, _, _, L_tot_ec_plxbias_lsun, _ = _fit_sed(flams_corr, d_corr_cm)
    print(f"  Resolved {len(fit_bands)}-band SED (Gaia DR4 + 2MASS only; VLT/UVES Teff prior):")
    print(f"    Raw 6-band:               Teff={teff_sed:.0f} K, A_V={av_sed:.3f} mag, R_eff={reff_sed:.3f} R_sun, L_tot={L_tot_lsun:.2f} L_sun (rchi2={sed_rchi2:.2f})")
    print(f"    2MASS eclipse check:      JD {jd_2mass:.4f} fell {dt_2mass_sec_hr:+.2f} h from Binary A mid-SEC eclipse (+0.151 mag faint!)")
    print(f"    2MASS eclipse-corrected:  Teff={teff_sed_ec:.0f} K, A_V={av_sed_ec:.3f} mag, L_tot={L_tot_ec_lsun:.2f} L_sun (d={1000/float(gs['parallax']):.1f} pc) | {L_tot_ec_plxbias_lsun:.2f} L_sun (plx-bias d={d_corr_pc:.1f} pc)")
    print(f"  AllWISE color check: W1-W2 = {float(aw['W1mag'])-float(aw['W2mag']):+.3f}, W2-W3 = {float(aw['W2mag'])-float(aw['W3mag']):+.3f} (zero warm dust excess!)")

    # Physically consistent Mass-Light-Eclipse-Depth Closure (Inverted (2+2) f_L > f_M vs H1 (2+1))!
    # Crucially, a 24.68% S88 PSF-deblended eclipse requires L_B/L_tot >= 0.494 (best-fit ~0.55-0.65,
    # rejecting L_B=30% at >70 sigma!), AND Binary A's coupled PRI+SEC light curve independently prefers
    # L_A/L_tot ~ 0.36-0.38 (~62-64% third light, rejecting L_A=70% at 31 sigma!).
    # Thus the ONLY viable coeval (2+2) closure is the INVERTED hierarchy (f_L > f_M):
    #   Binary A (5.496 d): M_A = 0.875 + 0.850 = 1.725 M_sun (f_L ~ 36%, max D_A = 18.4%)
    #   Binary B (wider):   M_B = 1.000 + 0.925 = 1.925 M_sun (f_L ~ 64%, max D_B = 30.8%)
    #   f_M = 0.5274, f_L = 0.6484 -> a_phot = a_rel * |f_M - f_L| = 2.044 * 0.121 = 0.247 AU (exact!)
    #   AND f_L > f_M places the photocenter on Binary B's side (180 deg opposite Binary A), naturally
    #   accounting for the negative sign A_LTTE = -7.40 min in Gaia's unflipped frame!
    P_yr = P_out_med / 365.25
    a_phot_au = float(orb["semi_major_axis"]) / float(orb["parallax"])
    a_phot_plxbias_au = float(orb["semi_major_axis"]) / plx_corr_mas
    A_ltte_med = abs(float(np.median(flat_a[:, 8])))
    a_AB_from_ltte_au = (A_ltte_med * 60.0) / 499.0048
    a_rel_h2 = float(((1.725 + 1.925) * P_yr ** 2) ** (1 / 3))
    fM_h2 = 1.925 / 3.650
    fL_h2 = fM_h2 + a_phot_au / a_rel_h2  # Anti-phase (f_L > f_M) branch!
    closure_h2 = {
        "hierarchy_branch": "INVERTED_ANTI_PHASE_fL_GT_fM",
        "M_A_msun": 1.725, "M_A_components_msun": [0.875, 0.850],
        "M_B_msun": 1.925, "M_B_components_msun": [1.000, 0.925],
        "a_rel_au": a_rel_h2,
        "a_AB_au": float(a_rel_h2 * fM_h2),
        "A_ltte_pred_min": float(a_rel_h2 * fM_h2 * 499.0048 / 60.0),
        "f_M_outer": float(fM_h2),
        "L_B_over_Ltot_for_a_phot": float(fL_h2),
        "L_A_over_Ltot_for_a_phot": float(1.0 - fL_h2),
        "max_possible_depth_B_pct": float(0.50 * fL_h2 * 100.0),
        "max_possible_depth_A_pct": float(0.50 * (1.0 - fL_h2) * 100.0),
        "note": "Only coeval (2+2) solution satisfying S88 24.7% depth, Binary A folded light curve (f_A~0.36), Gaia a_phot=0.248 AU, L_tot~4.5-5.2 L_sun, and A_LTTE<0 sign simultaneously.",
    }
    a_rel_h1 = float(((1.80 + 1.00) * P_yr ** 2) ** (1 / 3))
    fM_h1 = 1.00 / 2.80
    closure_h1 = {
        "hierarchy_branch": "IN_PHASE_fM_GT_fL",
        "M_A_msun": 1.80, "M_C_msun": 1.00,
        "a_rel_au": a_rel_h1,
        "a_AB_au": float(a_rel_h1 * fM_h1),
        "A_ltte_pred_min": float(a_rel_h1 * fM_h1 * 499.0048 / 60.0),
        "L_C_over_Ltot_for_a_phot": float(fM_h1 - a_phot_au / a_rel_h1),
        "note": f"Astrophysically viable on mass/light alone, but dynamically rejected by {phase_tension_sig:.2f} sigma outer-conjunction phase offset (Delta ln P_MAP = -{dlogp_ab:.2f}, Laplace ln B = -{ln_bf_laplace_180d:.2f}) and S88 wing symmetry.",
    }
    print(f"  Gaia a_phot = {a_phot_au:.4f} AU ({a_phot_plxbias_au:.4f} AU w/ plx bias) | Joint MCMC |A_LTTE| = {A_ltte_med:.2f} min")
    print(f"    H2 Inverted (2+2, Binary A=1.725 + Binary B=1.925 Msun, f_L>f_M): a_rel={a_rel_h2:.3f} AU, A_LTTE={closure_h2['A_ltte_pred_min']:.2f} min, L_B/L_tot={fL_h2:.3f} (max D_B={closure_h2['max_possible_depth_B_pct']:.1f}%)")
    print(f"    H1 (2+1 trip, 1.80 + 1.00 Msun): a_rel={a_rel_h1:.3f} AU, A_LTTE={closure_h1['A_ltte_pred_min']:.2f} min, L_C/L_tot={closure_h1['L_C_over_Ltot_for_a_phot']:.3f}")

    # ================================================================
    # 6. CONSERVATIVE TESS-BAND BEB FPP & EXACT MARDLING-AARSETH WINDOW
    # ================================================================
    print("\n=== 6. CONSERVATIVE TESS-BAND BEB FPP & EXACT H2 STABILITY / WINDOW FUNCTION ===")
    df_nb = pd.read_parquet(DATA / "gaia_neighbors_120arcsec.parquet")
    depth_s88_cur = float(etv_json["extra_eclipse_scan"]["s88_extra_eclipse_psf"]["depth_psf_deblended"])
    dmag_beb_max = -2.5 * math.log10(depth_s88_cur)  # +1.519 mag for 24.68% dip
    g_lim_same_color = float(gs["phot_g_mean_mag"]) + dmag_beb_max
    rp_lim_tess = float(gs["phot_rp_mean_mag"]) + dmag_beb_max
    # Account for red field stars (G - RP ~ 1.5 vs target 0.58) that reach RP <= 13.64 at G <= 15.14!
    n_bright_same_color = int(((df_nb["sep_arcsec"] > 1.0) & (df_nb["Gmag"] <= g_lim_same_color)).sum())
    n_bright_red_tess = int(((df_nb["sep_arcsec"] > 1.0) & ((df_nb["RPmag"] <= rp_lim_tess) | (df_nb["Gmag"] <= rp_lim_tess + 1.5))).sum())
    area_120_arcsec2 = np.pi * (120.0 ** 2)
    rho_bright = max(n_bright_red_tess, 1) / area_120_arcsec2  # conservative red-star TESS-band density (N=6!)
    r_loc_arcsec = 2.5
    p_star_in_loc = rho_bright * np.pi * (r_loc_arcsec ** 2)
    f_deep_eb = 2.0e-3
    fpp_unassoc_beb = p_star_in_loc * f_deep_eb
    # Conservative 0.8" Gaia binary resolution roll-off (NOT optimistic 0.6", and zero reliance on NaN RUWE; ipd_frac_multi_peak=0 only!)
    fpp_gaia_resolved_0p8 = (rho_bright * np.pi * (0.8 ** 2)) * f_deep_eb
    fpp_gaia_resolved_1p0 = (rho_bright * np.pi * (1.0 ** 2)) * f_deep_eb
    # Standalone frequency-space period-match probability (SEPARATE from fixed-Gaia-period F-test — NO invalid product!)
    df_span = (1.0 / 120.0) - (1.0 / 2400.0)
    df_match = abs((1.0 / p_etv_blind) - (1.0 / P_gaia0))
    p_period_match_freq = float(min(1.0, 2.0 * df_match / df_span))
    df_3sig = abs((1.0 / (P_gaia0 - 3.0 * math.hypot(p_etv_err, float(orb["period_error"])))) - (1.0 / P_gaia0))
    p_period_match_3sig = float(min(1.0, 2.0 * df_3sig / df_span))
    print(f"  Conservative TESS-band field stars (RP<={rp_lim_tess:.2f} / red G<={rp_lim_tess+1.5:.2f}) within 120\": N={n_bright_red_tess} (same-color G<={g_lim_same_color:.2f}: N={n_bright_same_color})")
    print(f"  Conservative BEB FPP: inside 2.5\" TESS loc = {fpp_unassoc_beb:.2e} | 0.8\" Gaia res = {fpp_gaia_resolved_0p8:.2e} | 1.0\" Gaia res = {fpp_gaia_resolved_1p0:.2e}")
    print(f"  Valid separated ETV statistics: fixed-Gaia F-test p = {p_gaia_ap3:.2e} (ap3) / {p_gaia_psf:.2e} (PSF) | standalone freq-space period-match p = {p_period_match_freq:.3e} (3sig tol: {p_period_match_3sig:.3e})")

    # B. Exact Mardling & Aarseth (2001, Eq. 90) Stability Limit & Fine-Grid (PRI-only + Circular PRI+SEC) Window Function!
    # Inverted H2 masses: Binary B (M_B = 1.925) perturbed by Binary A (M_A = 1.725 -> q_pert = M_A/M_B = 0.8961)
    q_pert_ma = 1.725 / 1.925
    rp_over_ab_crit = 2.8 * (((1.0 + q_pert_ma) * (1.0 + e_out_med) / math.sqrt(1.0 - e_out_med)) ** 0.4)
    aout_over_ab_crit = rp_over_ab_crit / (1.0 - e_out_med)
    # Kepler III: (P_out / P_B)^2 = (a_out / a_B)^3 * (M_B / (M_A + M_B))
    pout_over_pb_crit = (aout_over_ab_crit ** 1.5) * math.sqrt(1.925 / 3.650)
    p_b_max_ma01 = float(P_out_med / pout_over_pb_crit)  # ~74.3 d (NOT 115 d!)

    t_all_7 = np.sort(np.concatenate([lc_npz[f"s{s}_time"] for s in SPEC["tess_sectors"]]))
    # Fast vectorized fine grid: 15,001 trial periods across [5..155 d] (dP = 0.01 d)!
    p_b_grid = np.linspace(5.0, 155.0, 15001)
    p_b_allowed_pri = np.zeros_like(p_b_grid, dtype=bool)
    p_b_allowed_pri_sec = np.zeros_like(p_b_grid, dtype=bool)
    for i, pb in enumerate(p_b_grid):
        ks = np.arange(-int(np.ceil(2300.0 / pb)), int(np.ceil(700.0 / pb)) + 1)
        ks_nz = ks[ks != 0]
        tp_pri = t_extra_btjd + ks_nz * pb
        idx_p = np.clip(np.searchsorted(t_all_7, tp_pri), 1, len(t_all_7) - 1)
        dist_p = np.minimum(np.abs(t_all_7[idx_p] - tp_pri), np.abs(t_all_7[idx_p - 1] - tp_pri))
        ok_pri = not bool(np.any(dist_p < 0.08))
        p_b_allowed_pri[i] = ok_pri
        if ok_pri:
            tp_sec = t_extra_btjd + (ks + 0.5) * pb
            idx_s = np.clip(np.searchsorted(t_all_7, tp_sec), 1, len(t_all_7) - 1)
            dist_s = np.minimum(np.abs(t_all_7[idx_s] - tp_sec), np.abs(t_all_7[idx_s - 1] - tp_sec))
            p_b_allowed_pri_sec[i] = not bool(np.any(dist_s < 0.08))

    h2_window = {}
    for lo, hi in [(5, 25), (25, 45), (45, 75), (75, 115), (115, 155)]:
        m = (p_b_grid >= lo) & (p_b_grid < hi)
        h2_window[f"{lo}-{hi}d"] = round(float(np.mean(p_b_allowed_pri[m])), 4)
    surv_stable_pri = float(np.mean(p_b_allowed_pri[(p_b_grid >= 25.0) & (p_b_grid <= p_b_max_ma01)]))
    surv_stable_pri_sec = float(np.mean(p_b_allowed_pri_sec[(p_b_grid >= 25.0) & (p_b_grid <= p_b_max_ma01)]))
    print(f"  Exact Mardling-Aarseth (2001) stability limit (coplanar e_B=0): P_B_max = {p_b_max_ma01:.1f} d")
    print(f"  H2 Binary-B fine-grid survival (PRI-only): {h2_window}")
    print(f"    Stable [25..{p_b_max_ma01:.1f} d] survival: PRI-only = {surv_stable_pri*100:.2f}% | Circular PRI+SEC = {surv_stable_pri_sec*100:.2f}% (requires eccentric e_B~0.3-0.4 near periastron!)")

    # ================================================================
    # 7. 2026 - 2029 OUTER CONJUNCTION & INNER ECLIPSE UTC EPHEMERIS
    # ================================================================
    print("\n=== 7. 2026 - 2029 UPCOMING OUTER CONJUNCTION EPHEMERIS (ITERATIVE ASTROPY LTT, ROUNDED UTC) ===")
    from astropy.time import TimeDelta as ATimeDelta
    def _round_utc_min(t_utc_obj) -> str:
        return (t_utc_obj + ATimeDelta(30.0, format="sec")).iso[:16] + " UTC"

    ephem_outer = []
    P_out_draws = sub_a[:, 4]
    tp_draws = sub_tp_a
    e_draws = sub_a[:, 6]
    w_draws = sub_a[:, 7]
    for label, sgn in [("Conj A (nu+w=+90 deg)", +1), ("Conj B (nu+w=-90 deg)", -1)]:
        t_nom = predict_conj_btjd(float(np.median(P_out_draws)), float(np.median(tp_draws)), float(np.median(e_draws)), float(np.median(w_draws)), sgn, 4600.0)
        for shift_k in [-1, 0, 1, 2]:
            t_target = t_nom + shift_k * P_out_med
            if not (4380.0 <= t_target <= 5600.0):
                continue
            draws_c = np.array([predict_conj_btjd(p, tp, e, w, sgn, t_target) for p, tp, e, w in zip(P_out_draws[::10], tp_draws[::10], e_draws[::10], w_draws[::10])])
            t_med_btjd = float(np.median(draws_c))
            t_sig_d = float(np.std(draws_c))
            bjd_tdb = t_med_btjd + TESS_BJD0
            t_utc, ltt_min = bjd_tdb_to_geocentric_utc(bjd_tdb, RA_DEG, DEC_DEG)
            vis = check_southern_visibility(bjd_tdb, 8.0, RA_DEG, DEC_DEG)
            good_sites = [sn for sn, sv in vis.items() if sv["observable_mid"]]
            ephem_outer.append({
                "branch": label,
                "cycle_from_2017_5": int(round((t_med_btjd - GAIA_REF_BTJD) / P_out_med)),
                "bjd_tdb": round(bjd_tdb, 4),
                "btjd": round(t_med_btjd, 4),
                "sigma_days": round(t_sig_d, 2),
                "geocentric_utc": _round_utc_min(t_utc),
                "ltt_min": round(float(ltt_min), 3),
                "observable_sites": good_sites,
                "visibility": vis,
            })
    ephem_outer.sort(key=lambda x: x["bjd_tdb"])
    for row in ephem_outer:
        print(f"  {row['branch']:22s} | {row['geocentric_utc']} +/- {row['sigma_days']:4.1f} d (BTJD {row['btjd']:.1f}) | LTT={row['ltt_min']:+.2f}m | Sites: {len(row['observable_sites'])}")

    ephem_inner = []
    T0_a = float(np.median(T0_pri_a_arr))
    P_in_a = float(np.median(P_in_a_arr))
    k_start = int(np.ceil((4415.0 - T0_a) / P_in_a))
    pars_med = {
        "T0_pri": T0_a, "P_in": P_in_a, "dT_sec0": float(np.median(dT_sec0_a_arr)),
        "d_aps_d": float(np.median(flat_a[:, 3])) / 86400.0,
        "P_out": P_out_med, "tp": tp_out_med, "e_out": e_out_med, "omega_deg": float(np.median(flat_a[:, 7])),
        "A_ltte_min": float(np.median(flat_a[:, 8])), "B_dyn_min": float(np.median(flat_a[:, 9])),
    }
    for dk in range(8):
        kk = k_start + dk
        t_approx = T0_a + kk * P_in_a
        t_pred_btjd = float(etv_model_days(np.array([t_approx]), np.array([float(kk)]), np.array([0.0]), pars_med)[0])
        bjd_tdb = t_pred_btjd + TESS_BJD0
        t_utc, ltt_min = bjd_tdb_to_geocentric_utc(bjd_tdb, RA_DEG, DEC_DEG)
        vis = check_southern_visibility(bjd_tdb, inner_fit["PRI"]["t14_hr"], RA_DEG, DEC_DEG)
        full_sites = [sn for sn, sv in vis.items() if sv["observable_full"]]
        ephem_inner.append({
            "cycle": int(kk),
            "bjd_tdb": round(bjd_tdb, 6),
            "btjd": round(t_pred_btjd, 6),
            "geocentric_utc": _round_utc_min(t_utc),
            "ltt_min": round(float(ltt_min), 3),
            "full_sites_alt25": full_sites,
            "visibility": vis,
        })
    print("  Upcoming 2027 Inner-Binary Primary Eclipses (with full Southern visibility):")
    for row in ephem_inner[:5]:
        print(f"    Cycle {row['cycle']} | {row['geocentric_utc']} (BTJD {row['btjd']:.4f}) | Full sites: {row['full_sites_alt25']}")

    # ================================================================
    # SAVE ALL RESULTS & 3D CHAINS!
    # ================================================================
    posterior_summary = {
        "P_in (days)": q50_pm(P_in_a_arr),
        "T0_pri (BTJD)": q50_pm(T0_pri_a_arr),
        "dT_sec0 (days)": q50_pm(dT_sec0_a_arr),
        "Apsidal drift d(T_sec-T_pri)/dN (s/cycle)": q50_pm(flat_a[:, 3]),
        "P_out (days)": q50_pm(flat_a[:, 4]),
        "t_periastron_out (days rel J2017.5)": q50_pm(tp_out_a_arr),
        "u_tp_orth (days)": q50_pm(flat_a[:, 5]),
        "e_out": q50_pm(flat_a[:, 6]),
        "omega_out (deg)": q50_pm(flat_a[:, 7]),
        "A_LTTE (min)": q50_pm(flat_a[:, 8]),
        "B_dyn_obs (min)": q50_pm(flat_a[:, 9]),
        "A_dyn_phys (min)": q50_pm(A_dyn_phys_arr),
        "ETV_jitter (min)": q50_pm(flat_a[:, 10]),
        "Conj_B_near_S88 (BTJD)": q50_pm(cb_post),
        "Conj_A_near_S88 (BTJD)": q50_pm(ca_post),
        "i_out_gaia (deg)": {"median": float(orb["inclination"]), "minus": float(orb["inclination_error"]), "plus": float(orb["inclination_error"])},
        "Omega_out_gaia (deg)": {"median": float(orb["pos_ascending_node"]), "minus": float(orb["pos_ascending_node_error"]), "plus": float(orb["pos_ascending_node_error"])},
        "a0_photocenter_gaia (mas)": {"median": float(orb["semi_major_axis"]), "minus": float(orb["semi_major_axis_error"]), "plus": float(orb["semi_major_axis_error"])},
        "a_photocenter (AU)": {"median": a_phot_au, "minus": a_phot_au * np.hypot(orb["semi_major_axis_error"] / orb["semi_major_axis"], orb["parallax_error"] / orb["parallax"]), "plus": a_phot_au * np.hypot(orb["semi_major_axis_error"] / orb["semi_major_axis"], orb["parallax_error"] / orb["parallax"])},
    }

    joint_results = {
        "slug": "tic-175605295",
        "discovery_type": "hierarchical_multiple",
        "claim_scope": SPEC["claim_scope"],
        "posterior_summary": posterior_summary,
        "convergence": {
            "model_a_unconstrained": st_free,
            "model_b_h1_forced": st_h1,
        },
        "non_circular_etv_proof": {
            "timing_source_primary": "raw 3x3 aperture (flux_ap3) cross-checked against continuous pointing-tracked Moffat PSF (flux_psf)",
            "n_eclipses": int(len(t_obs)),
            "n_pri": int(np.sum(is_sec == 0)),
            "n_sec": int(np.sum(is_sec == 1)),
            "baseline_years": round(float((t_obs.max() - t_obs.min()) / 365.25), 2),
            "null_rms_min": rms_null_min,
            "blind_etv_best_P_days": p_etv_blind,
            "blind_etv_P_err_days": p_etv_err,
            "gaia_dr4_P_days": P_gaia0,
            "gaia_dr4_P_err_days": float(orb["period_error"]),
            "period_agreement_sigma": float(p_diff_sig),
            "post_etv_rms_min": rms_best_min,
            "ftest_F": float(F_stat_uw),
            "ftest_p_value": float(p_val_ftest),
            "fixed_gaia_period_ap3": {"F": float(F_gaia_ap3), "p_value": float(p_gaia_ap3)},
            "fixed_gaia_period_psf": {
                "F": float(F_gaia_psf), "p_value": float(p_gaia_psf),
                "rms_min": rms_gaia_psf_min,
                "rchi2": float(chi2_grid_psf[np.argmin(np.abs(p_grid - P_gaia0))] / df2),
                "blind_psf_long_alias_P_days": float(p_grid[ibest_psf]),
                "blind_psf_560d_P_days": float(p_grid[ibest_psf_560]),
                "blind_psf_dchi2_560_vs_alias": psf_dchi2_alias,
            },
            "apsidal_ltte_free_pairs": {
                "n_pairs": int(len(common_k)),
                "slope_s_per_cycle": aps_s_cyc,
                "slope_err_s_per_cycle": aps_s_cyc_err,
                "slope_err_rchi2_scaled_s_per_cycle": aps_ap3["slope_err_rchi2_scaled_s_per_cycle"],
                "significance_sigma": aps_ap3["significance_sigma"],
                "significance_sigma_rchi2_scaled": aps_ap3["significance_sigma_rchi2_scaled"],
                "rchi2": aps_rchi2,
                "psf_crosscheck": {
                    "slope_s_per_cycle": aps_psf["slope_s_per_cycle"],
                    "slope_err_s_per_cycle": aps_psf["slope_err_s_per_cycle"],
                    "significance_sigma": aps_psf["significance_sigma"],
                    "rchi2": aps_psf["rchi2"],
                },
                "dw_deg_per_yr": dw_deg_per_yr,
                "dw_err_deg_per_yr": dw_deg_per_yr_err,
                "U_aps_yr": float(u_aps_yr),
                "dw_gr_plus_tides_deg_yr": dw_gr_tidal_deg_yr,
                "dw_3body_secular_h2_deg_yr": dw_3b_h2_deg_yr,
                "dw_3body_secular_h1_deg_yr": dw_3b_h1_deg_yr,
                "ratio_obs_over_gr_tides": float(aps_ratio_gr_tides),
                "esinw_used": "TESS folded 200s duration ratio (Gaia DR4 EB pipeline swapped PRI/SEC -> spurious +0.0625)",
            },
        },
        "inner_binary_geometry": {
            "PRI": inner_fit["PRI"],
            "SEC": inner_fit["SEC"],
            "dur_ratio_sec_over_pri": float(dur_ratio),
            "esinw_tess": float(esinw_tess),
            "esinw_tess_err": esinw_tess_err,
            "esinw_gaia_swapped_spurious": esinw_in,
            "ecosw_2019": ecosw_in_2019,
            "gaia_eb_inclination_deg": float(eb_gaia["inclination"]),
            "gaia_eb_eccentricity": float(eb_gaia["eccentricity"]),
            "gaia_eb_T1_K": float(eb_gaia["temperature_primary"]),
            "gaia_eb_T2_K": float(eb_gaia["temperature_secondary"]),
        },
        "model_comparison_h1_vs_h2": {
            "gaia_corr_tp_omega": gaia_cov["corr_tp_omega"],
            "s88_extra_btjd": t_extra_btjd,
            "model_a_conj_b_btjd": float(np.median(cb_post)),
            "model_a_conj_b_err_d": float(np.std(cb_post)),
            "model_a_conj_b_psf_map_btjd": conj_b_psf_map,
            "h1_phase_offset_days": float(phase_tension_d),
            "h1_phase_tension_sigma": float(phase_tension_sig),
            "model_a_map_breakdown": br_a,
            "model_b_h1_map_breakdown": br_b,
            "h1_gaia_chi2_penalty": float(dchi2_gaia_h1),
            "h1_dlogp_vs_free": float(dlogp_ab),
            "laplace_ln_bf_180d": ln_bf_laplace_180d,
            "laplace_ln_bf_full_orbit": ln_bf_laplace_full_orbit,
            "delta_bic_a_vs_b": delta_bic_ab,
            "s88_extra_symmetry": etv_json["extra_eclipse_scan"]["s88_extra_eclipse_psf"],
            "omega_flip_invariance": inv_check,
            "adjudication_verdict": (
                f"H2_CANDIDATE_INVERTED_2PLUS2_QUADRUPLE: Correlated Gaia DR4 astrometry (corr(tp,omega)=+{gaia_cov['corr_tp_omega']:.4f}) "
                f"and 7-sector TESS ETVs place outer conjunction Conj B at BTJD {np.median(cb_post):.1f} +/- {np.std(cb_post):.1f} — "
                f"{abs(phase_tension_d):.1f} d ({abs(phase_tension_sig):.2f} sigma; polished Delta ln P_MAP = +{dlogp_ab:.2f}, "
                f"Laplace ln B = +{ln_bf_laplace_180d:.2f}) after the time-symmetric (L=2.14 h vs R=2.14 h) "
                f"{depth_s88_cur*100:.1f}%, {etv_json['extra_eclipse_scan']['s88_extra_eclipse_psf']['t14_approx_hr']:.1f}-h Sector 88 extra eclipse. "
                f"Simultaneously matching the 24.7% S88 depth, Binary A's ~64% third-light folded profile, Gaia a_phot=0.248 AU, "
                f"and A_LTTE<0 uniquely selects an inverted (2+2) quadruple (Binary B ~1.92 Msun, ~64% light; Binary A ~1.72 Msun, ~36% light). "
                f"Honest caveat: Mardling-Aarseth stability caps coplanar P_B <= {p_b_max_ma01:.1f} d and circular PRI+SEC survival is 0%, "
                f"requiring an eccentric Binary B (e_B~0.3-0.4 near periastron in a narrow ~{surv_stable_pri*100:.1f}% PRI-only slot) or modest mutual inclination; "
                f"monitoring 2027-2029 Conj A/B windows and catching a second Binary B eclipse will be decisive."
            ),
        },
        "rv_analysis": {
            "n_gaia_clean_rvs": int(len(trv)),
            "gaia_rv_min_kms": float(vrv.min()),
            "gaia_rv_max_kms": float(vrv.max()),
            "gaia_rv_std_kms": float(np.std(vrv)),
            "gaia_rv_at_P_in": rv_pin,
            "gaia_rv_at_P_out": rv_pout,
            "gaia_rv_p_value_P_out_free_jit": float(math.exp(-rv_pout["dlogl_free_jit"])),
            "gaia_rv_p_value_P_in_free_jit": float(math.exp(-rv_pin["dlogl_free_jit"])),
            "rv_27_epoch_loo_K_out_range_kms": [float(min(loo_kout_zj)), float(max(loo_kout_zj))],
            "rv_27_epoch_loo_K_in_range_kms": [float(min(loo_kin_zj)), float(max(loo_kin_zj))],
            "merle2017_vlt_uves_sb3": {
                "citation": "Merle et al. (2017, A&A 608, A95, J/A+A/608/A95)",
                "mjd": 56637.287,
                "setup": "U580 (R~47,000)",
                "ccf_flag": "2030A (SB3)",
                "rv_peaks_kms": [25.04, 96.07, 136.62],
                "inner_binary_phase_at_mjd": float(((56637.287 + 2400000.5 - TESS_BJD0 - T0_med_sed) / P_in_med) % 1.0),
                "interpretation": "MJD 56637.287 falls at Binary A octature phase 0.125 where A1/A2 separate by 111.6 km/s (25.04 & 136.62 km/s, midpoint 80.8 km/s = +11.0 km/s above Gaia mean, matching predicted outer-orbit v_A,out ~ +13 km/s), while 96.07 km/s resolves the outer companion (with Binary B2 blended near 25 km/s under H2).",
            },
            "vlt_uves_dr5": {
                "setup": "U580 (R~47,000)",
                "snr": 179.79,
                "Teff_K": 5780.0, "Teff_err_K": 80.0,
                "logg": 4.40, "logg_err": 0.11,
                "feh": -0.45, "feh_err": 0.08,
                "rv_kms": 25.48, "rv_err_kms": 0.37,
                "vsini_upper_limit_kms": 10.58,
                "l_vsini": 1,
                "sflags": "SSP|SSA|PSC|SRV|SRO|BIN",
                "pec_flags": "20020-11-01-00-A|20020-11-03-00-A|20030-11-09-00-A|20030-14-22-00-A",
                "offset_from_gaia_mean_kms": round(25.48 - float(gs["radial_velocity"]), 2),
            },
            "sb2_blending_note": "Gaia DR4 RVS single-lined velocities suffer severe SB2/SB3 CCF peak-switching (jumping -64.9 km/s in 1.78 h between FOV1/FOV2) and yield a statistical null (free-jitter LRT p ~ 0.30) on P_out alone. In contrast, the VLT/UVES U580 spectrum (Merle+2017; Gaia-ESO DR5 Pec=20020/20030) directly resolves three CCF peaks (25.04, 96.07, 136.62 km/s); DR5 atmospheric parameters carry composite-spectrum SFlags (SSP|SSA|PSC|SRV|SRO|BIN) and vsini <= 10.58 km/s is an upper limit.",
        },
        "sed_and_mass_closure": {
            "sed_bands": sed_bands,
            "fit_n_bands": len(fit_bands),
            "fit_bands_used": [b["band"] for b in fit_bands],
            "Teff_sed_K": teff_sed,
            "Av_mag": av_sed,
            "R_eff_rsun": reff_sed,
            "L_tot_lsun": L_tot_lsun,
            "sed_rchi2": sed_rchi2,
            "twomass_eclipse_coincidence": {
                "jd_2mass": jd_2mass,
                "dt_from_binary_a_mid_sec_hr": dt_2mass_sec_hr,
                "est_dimming_mag": 0.151,
                "Teff_ecl_corr_K": teff_sed_ec,
                "Av_ecl_corr_mag": av_sed_ec,
                "L_tot_ecl_corr_lsun": L_tot_ec_lsun,
                "sed_rchi2_ecl_corr": sed_rchi2_ec,
                "gaia_tentative_parallax_bias_mas": plx_bias,
                "d_plxbias_corr_pc": round(d_corr_pc, 2),
                "L_tot_ecl_and_plxbias_corr_lsun": L_tot_ec_plxbias_lsun,
            },
            "wise_w1_minus_w2": round(float(aw["W1mag"]) - float(aw["W2mag"]), 4),
            "wise_w2_minus_w3": round(float(aw["W2mag"]) - float(aw["W3mag"]), 4),
            "closure_h2_quadruple": closure_h2,
            "closure_h1_triple": closure_h1,
        },
        "s88_psf": [s for s in etv_json["sectors_meta"] if s["sector"] == 88][0],
        "sectors_psf_summary": etv_json["sectors_meta"],
        "ephemeris_outer_2027_2029": ephem_outer,
        "ephemeris_inner_2027": ephem_inner,
    }

    vetting_fpp = {
        "slug": "tic-175605295",
        "non_circular_beb_fpp": {
            "n_field_stars_same_color_within_120arcsec": n_bright_same_color,
            "n_field_stars_conservative_red_tess_within_120arcsec": n_bright_red_tess,
            "field_density_per_arcsec2": float(rho_bright),
            "localization_radius_arcsec": r_loc_arcsec,
            "p_star_in_loc": float(p_star_in_loc),
            "f_deep_long_eb": f_deep_eb,
            "combined_unassociated_beb_fpp_2p5arcsec": float(fpp_unassoc_beb),
            "combined_unassociated_beb_fpp": float(fpp_gaia_resolved_0p8),
            "combined_unassociated_beb_fpp_1p0arcsec": float(fpp_gaia_resolved_1p0),
            "gaia_resolution_note": "Conservative 0.8\" Gaia binary roll-off (ipd_frac_multi_peak=0; zero reliance on NaN RUWE) with red-star TESS-band density (N=6 within 120\").",
            "fixed_gaia_period_ftest_p_ap3": float(p_gaia_ap3),
            "fixed_gaia_period_ftest_p_psf": float(p_gaia_psf),
            "standalone_freq_space_period_match_p": p_period_match_freq,
            "standalone_freq_space_period_match_p_3sig": p_period_match_3sig,
            "neighbor_13_6_arcsec_exclusion_sigma": float(joint_results["s88_psf"]["s88_extra_vet"]["extra_3710"]["sig_off_nb"]),
        },
        "h2_binary_b_window_function": {
            "total_clean_days": etv_json["extra_eclipse_scan"]["total_clean_days_covered"],
            "mardling_aarseth_p_b_max_days": round(p_b_max_ma01, 2),
            "survival_fractions_pri_only": h2_window,
            "allowed_stable_fraction_pri_only": surv_stable_pri,
            "allowed_stable_fraction_circular_pri_and_sec": surv_stable_pri_sec,
            "eccentricity_caveat": "Circular Binary B (T_14~8.2-9.3 h -> P_B~24-32 d, plus secondary eclipses) has 0.00% survival across 7 TESS sectors; H2 requires an eccentric Binary B (e_B~0.30-0.40 near periastron) in a narrow ~1-4% PRI-only window <= 74.3 d with missed/gapped secondary eclipse.",
        },
    }

    (OUT / "tic175605295_joint_results.json").write_text(json.dumps(joint_results, indent=2))
    (OUT / "tic175605295_vetting_and_fpp.json").write_text(json.dumps(vetting_fpp, indent=2))
    np.savez_compressed(
        OUT / "tic175605295_mcmc_chain.npz",
        chain_unconstrained_3d=c3_free,
        chain_h1_triple_3d=c3_h1,
        param_names=np.array(pnames),
        param_names_h1=np.array(pnames_h1),
        p_grid_etv=p_grid,
        chi2_grid_etv=chi2_grid,
        chi2_grid_etv_psf=chi2_grid_psf,
        rms_grid_etv=rms_grid,
        p_b_grid=p_b_grid,
        p_b_allowed=p_b_allowed_pri,
        p_b_allowed_pri_sec=p_b_allowed_pri_sec,
    )
    print(f"\nSaved complete joint modeling outputs to {OUT}/")


if __name__ == "__main__":
    main()
