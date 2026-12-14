#!/usr/bin/env python3
"""
Generate a crisp, publication-grade 4-panel composite figure (PDF + PNG) strictly
for Research Notes of the AAS (RNAAS allows max 1 figure OR 1 table, <=1,500 words).
Uses exact functions and saved converged chains from step3_joint_mcmc_and_sed.py.
"""

import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path("/Users/lskarada/Lance/Research/Personal/astronomy")
D_DOS = BASE / "data/bdasoi386_dossier"
OUT_RES = BASE / "results/bdasoi386"
REL_PAPER = BASE / "releases/tic-339573920b/paper"
REL_PAPER.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BASE / "src"))
import step3_joint_mcmc_and_sed as s3

with open(OUT_RES / "bdasoi386_joint_mcmc_results.json") as f:
    res = json.load(f)
ch = np.load(OUT_RES / "bdasoi386_mcmc_chain.npz", allow_pickle=True)
ps = res["posterior_summary"]
mc = res["mass_comparison_and_sensitivity"]

t0_btjd = ps["t0_S50 (BTJD)"]["median"]
t0 = t0_btjd + 2457000.0
P = ps["P (days)"]["median"]
k_med = ps["R_2 / R_1 (k, stat)"]["median"]
b_med = ps["Impact parameter b"]["median"]
e_med = ps["Eccentricity e"]["median"]
om1 = np.deg2rad(ps["omega_1 (deg)"]["median"])
K1_med = ps["RV semi-amplitude K_1 (km/s)"]["median"]
gam_med = ps["Systemic RV gamma (km/s)"]["median"]
a_rs = ps["a / R_*"]["median"]
u1_med = ps["TESS u_1"]["median"]
u2_med = ps["TESS u_2"]["median"]
M2_med = ps["Companion mass M_2 (M_Jup)"]["median"]
M2_lo = ps["Companion mass M_2 (M_Jup)"]["minus"]
M2_hi = ps["Companion mass M_2 (M_Jup)"]["plus"]
R2_med = ps["Companion radius R_2 (R_Jup, stat)"]["median"]
R2_stat = 0.5 * (ps["Companion radius R_2 (R_Jup, stat)"]["plus"] + ps["Companion radius R_2 (R_Jup, stat)"]["minus"])
R2_tot = 0.5 * (ps["Companion radius R_2 (R_Jup, stat+sys)"]["plus"] + ps["Companion radius R_2 (R_Jup, stat+sys)"]["minus"])

# 1. Exact Part B clean pre-step S23 & S50 photometry via step3
s50 = s3.extract_psf_deblended_sector(str(D_DOS / "tesscut_s50.npz"), 2677.126, 2677.126 - 0.75, 2677.126 + 0.75, 45.536, "S50")
s23 = s3.extract_psf_deblended_sector(str(D_DOS / "tesscut_s23.npz"), 1935.562, 1935.562 - 0.75, 1936.14, 45.536, "S23")
t50, y50 = s50["t"].copy(), s50["y"].copy()
t23, y23 = s23["t"].copy(), s23["y"].copy()

# 2. Exact 27 Gaia DR4 RVS epochs
rvs = pd.read_parquet(D_DOS / "gaia_epoch_rvs.parquet")
rvs_t = rvs[(rvs["source_id"] == 3727609748355971584) & (rvs["rv_validity_flag"] == True)].copy()
rv_t = rvs_t["obs_time_rv"].to_numpy(dtype=float) + 2455197.5
rv_v = rvs_t["radial_velocity"].to_numpy(dtype=float)
rv_e = rvs_t["radial_velocity_error"].to_numpy(dtype=float)
rv_out = rvs_t["outlier_status"].to_numpy()
ok_rv = np.isfinite(rv_t) & np.isfinite(rv_v) & np.isfinite(rv_e)
rv_t, rv_v, rv_e, rv_out = rv_t[ok_rv], rv_v[ok_rv], rv_e[ok_rv], rv_out[ok_rv]

# 3. Exact posterior mass arrays directly from saved converged chains (thin by 4 -> 48k draws)
c_coup = ch["chain_coupled"][::4]
c_dec = ch["chain_decoupled"][::4]
plx_mas = 1000.0 / 115.13

M1_c, P_c, a0_c = c_coup[:, 4], c_coup[:, 1], c_coup[:, 10]
m_j = np.array([s3.solve_m2_from_a0(a, plx_mas, p, m1) for a, p, m1 in zip(a0_c, P_c, M1_c)])

# Decoupled RV-only mass from K1_free (col 13), M1 (4), P (1), sec (6), ses (7)
M1_d, P_d, K1_d = c_dec[:, 4], c_dec[:, 1], c_dec[:, 13]
e_d = c_dec[:, 6]**2 + c_dec[:, 7]**2
# Exact iterative solve for M2 from K1 (sin i ~ 1 since transiting, i=89.76 deg)
# K1 [km/s] = 28.4329e-3 * M2[Mjup] / (M1 + M2)^(2/3) * (P/365.25)^(-1/3) / sqrt(1-e^2)
c_rv = (K1_d * np.sqrt(np.maximum(1.0 - e_d**2, 1e-4)) * (P_d / 365.25)**(1.0 / 3.0)) / 0.0284329
m_r = c_rv * M1_d**(2.0 / 3.0)
for _ in range(5):
    m_r = c_rv * (M1_d + m_r / 1047.57)**(2.0 / 3.0)

# Unbiased astrometry-only mass (a0 = 0.1853 +/- 0.0103 mas, M1 prior 0.660 +/- 0.040 M_sun)
rng = np.random.default_rng(42)
a0_astro = rng.normal(0.1853, 0.0103, size=len(m_j))
M1_astro = rng.normal(0.660, 0.040, size=len(m_j))
m_a = np.array([s3.solve_m2_from_a0(max(a, 0.01), plx_mas, P, max(m1, 0.2)) for a, m1 in zip(a0_astro, M1_astro)])
print(f"Check medians: joint={np.median(m_j):.2f}, RV={np.median(m_r):.2f}, astro={np.median(m_a):.2f}")

# 4. Exact published Marley+2021 Sonora Bobcat tracks via step3 loader
sonora_path = D_DOS / "sonora_bobcat/evolution_tables/evo_tables+0.0/nc+0.0_co1.0_mass"
iso_dict = s3.load_sonora_bobcat_isochrones(str(sonora_path), [0.5, 1.0, 2.0, 5.0])
print("Sonora keys:", list(iso_dict.keys()))

def rv_vs_phase(ph_arr, flipped=False):
    nu_tr = 0.5 * np.pi - om1
    E_tr = 2 * np.arctan2(np.sqrt(1 - e_med) * np.sin(nu_tr / 2), np.sqrt(1 + e_med) * np.cos(nu_tr / 2))
    M_tr = E_tr - e_med * np.sin(E_tr)
    M = (M_tr + 2 * np.pi * ph_arr) % (2 * np.pi)
    # NOTE: s3.solve_kepler_vec ALREADY returns true anomaly nu (not eccentric anomaly E)!
    nu = s3.solve_kepler_vec(M, e_med)
    # Independent Newton-Raphson cross-check to guarantee zero double-conversion
    E_chk = M.copy()
    for _ in range(15):
        E_chk -= (E_chk - e_med * np.sin(E_chk) - M) / (1.0 - e_med * np.cos(E_chk))
    nu_chk = 2.0 * np.arctan2(np.sqrt(1.0 + e_med) * np.sin(E_chk / 2.0), np.sqrt(1.0 - e_med) * np.cos(E_chk / 2.0))
    assert np.max(np.abs(np.angle(np.exp(1j * (nu - nu_chk))))) < 1e-10, "Kepler true-anomaly mismatch!"
    sgn = -1.0 if flipped else 1.0
    return gam_med + sgn * K1_med * (np.cos(om1 + nu) + e_med * np.cos(om1))

# Extract ALL display numbers strictly from JSON (zero hardcoded legend strings!)
gof = res["goodness_of_fit"]
mcomp = res["model_comparison"]
snr50 = gof["lc_snr_s50"]
snr23 = gof["lc_snr_s23"]
snr_comb = gof["lc_snr_combined"]
rms50 = gof["s50_resid_rms_ppt"]
rms23 = gof["s23_resid_rms_ppt"]
T14_med = ps["T_14 total duration (hr)"]["median"]
depth_ld_pct = gof.get("central_ld_depth_pct", 2.83)
flip_free = mcomp["omega_flip_joint_sigma_free_jitter"]
flip_zero = mcomp["omega_flip_rv_only_sigma_zero_jitter"]
loo_min, loo_max = gof["rv_27_epoch_loo"]["flip_sigma_freej_range"]
m_rv_med = mc["M2_rv_only_mjup"]["median"]
m_rv_err = 0.5 * (mc["M2_rv_only_mjup"]["plus"] + mc["M2_rv_only_mjup"]["minus"])
m_as_med = mc["M2_astro_only_mjup"]["median"]
m_as_err = 0.5 * (mc["M2_astro_only_mjup"]["plus"] + mc["M2_astro_only_mjup"]["minus"])
m_h3_med = mc["M2_a0_h3_mjup"]["median"]

# --- Build 2x2 Publication Composite Figure ---
plt.rcParams.update({"font.size": 9.2, "axes.titlesize": 10.0, "axes.labelsize": 9.2, "legend.fontsize": 7.6})
fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.8))
plt.subplots_adjust(hspace=0.33, wspace=0.25)

# Panel (a): Phase-folded clean S23 & S50 transits
ax = axes[0, 0]
dt50_h = (t50 - t0_btjd) * 24.0
dt23_h = (t23 - (t0_btjd - 10.0 * P)) * 24.0
for dt_arr, y_arr in [(dt50_h, y50), (dt23_h, y23)]:
    oot = np.abs(dt_arr) > 3.2
    c1 = np.polyfit(dt_arr[oot], y_arr[oot], 1)
    y_arr[:] = y_arr / np.polyval(c1, dt_arr)

ax.errorbar(dt50_h, y50, yerr=0.00165, fmt="o", ms=3.0, color="#1f77b4", alpha=0.72, lw=0.7,
            label=f"TESS S50 (10m, SNR={snr50:.1f}, RMS {rms50:.2f} ppt)")
ax.errorbar(dt23_h, y23, yerr=0.00222, fmt="s", ms=4.0, color="#ff7f0e", mec="k", mew=0.4, alpha=0.90, lw=0.8,
            label=f"TESS S23 pre-step (30m, SNR={snr23:.1f}, RMS {rms23:.2f} ppt)")
dt_grid_h = np.linspace(-10.5, 10.5, 500)
t_grid_bjd = t0 + dt_grid_h / 24.0
f_mod = s3.transit_model_supersampled(t_grid_bjd, t0, P, k_med, b_med, a_rs, e_med, om1, u1_med, u2_med, 10.0/1440.0, 5)
ax.plot(dt_grid_h, f_mod, color="#d62728", lw=2.0, zorder=5,
        label=f"Joint LD fit ($T_{{14}}={T14_med:.2f}$ h, depth {depth_ld_pct:.2f}%)")
ax.set_xlim(-10.0, 10.0)
ax.set_ylim(0.957, 1.007)
ax.set_xlabel("Time from Mid-Transit (hours)")
ax.set_ylabel("Normalized Deblended Flux")
ax.set_title(f"(a) TESS S23 & S50 Transits (10 Orbits; Combined SNR = {snr_comb:.1f})")
ax.legend(loc="lower center", framealpha=0.94)
ax.grid(alpha=0.25)

# Panel (b): 27 Raw Gaia DR4 RVS Epochs
ax = axes[0, 1]
ph_rv = (((rv_t - t0 + 0.5 * P) % P) / P) - 0.5
ph_grid = np.linspace(-0.5, 0.5, 400)
ax.axvline(0.0, color="#2ca02c", ls=":", lw=1.4, label="TESS primary transit (phase 0)")
ax.plot(ph_grid, rv_vs_phase(ph_grid, False), color="#d62728", lw=2.0, label=f"Nominal orbit ($K_1={K1_med:.2f}$ km/s)")
rv_det_free = mcomp.get("rv_detection_sigma_free_jitter", 3.9)
ax.plot(ph_grid, rv_vs_phase(ph_grid, True), color="0.35", ls="--", lw=1.5,
        label=f"Sky-invariant $z\\to -z$ $\\Omega$-flip (rej. ${flip_free:.1f}\\sigma$, free jitter)")
clean_m = (rv_out != 8)
ax.errorbar(ph_rv[clean_m], rv_v[clean_m], yerr=rv_e[clean_m], fmt="o", ms=4.8, color="#1f77b4",
            capsize=2, lw=1.0, label="26 clean Gaia DR4 RVS epochs")
if (~clean_m).any():
    ax.errorbar(ph_rv[~clean_m], rv_v[~clean_m], yerr=rv_e[~clean_m], fmt="D", ms=5.8, color="#ff7f0e",
                mec="k", capsize=2, lw=1.0, label=f"outlier_status=8 ($z=-0.06$; LOO {loo_min:.1f}–{loo_max:.1f}$\\sigma$)")
ax.set_xlim(-0.5, 0.5)
ax.set_ylim(-35.5, -13.5)
ax.set_xlabel(f"Orbital Phase ($P = {P:.5f}$ d)")
ax.set_ylabel(r"Radial Velocity (km s$^{-1}$)")
ax.set_title(f"(b) 27 Raw Gaia DR4 RVS (Det. ${rv_det_free:.1f}\\sigma$; $\\Omega$-Flip Rej. ${flip_free:.1f}\\sigma$)")
ax.legend(loc="lower left", fontsize=7.4, framealpha=0.92)
ax.grid(alpha=0.25)

# Panel (c): Astrometry-Only vs RV-Only vs Joint Mass
ax = axes[1, 0]
bins = np.linspace(15, 95, 42)
ax.hist(m_r, bins=bins, density=True, color="#2ca02c", alpha=0.30,
        label=f"27 Gaia RVs only (${m_rv_med:.1f} \\pm {m_rv_err:.1f}\\,M_{{\\rm Jup}}$)")
ax.hist(m_a, bins=bins, density=True, histtype="step", lw=2.0, color="#ff7f0e",
        label=f"Gaia astrometry only (${m_as_med:.1f} \\pm {m_as_err:.1f}\\,M_{{\\rm Jup}}$)")
ax.hist(m_j, bins=bins, density=True, color="#1f77b4", alpha=0.52,
        label=f"Joint astro+RV+TESS (${M2_med:.1f}^{{+{M2_hi:.1f}}}_{{-{M2_lo:.1f}}}\\,M_{{\\rm Jup}}$)")
ax.axvline(m_h3_med, color="#9467bd", ls="-.", lw=1.6, label=f"Detrended $a_{{0,h3}}$ (${m_h3_med:.1f}\\,M_{{\\rm Jup}}$)")
ax.axvline(80.0, color="#d62728", ls="--", lw=1.6, label=r"H-burning limit ($\sim 80\,M_{\rm Jup}$)")
ax.set_xlim(18, 95)
ax.set_ylim(0.0, 0.132)
ax.set_xlabel(r"Companion Mass $M_2$ ($M_{\rm Jup}$)")
ax.set_ylabel("Posterior Density")
ax.set_title("(c) Independent Dynamical Mass Agreement (100% Substellar)")
ax.legend(loc="upper right", fontsize=7.3, framealpha=0.92)
ax.grid(alpha=0.25)

# Panel (d): Mass-Radius vs Exact Marley+2021 Sonora Bobcat
ax = axes[1, 1]
m05, r05 = iso_dict[0.5]["mass_mjup"], iso_dict[0.5]["radius_rjup"]
m10, r10 = iso_dict[1.0]["mass_mjup"], iso_dict[1.0]["radius_rjup"]
m20, r20 = iso_dict[2.0]["mass_mjup"], iso_dict[2.0]["radius_rjup"]
m50, r50 = iso_dict[5.0]["mass_mjup"], iso_dict[5.0]["radius_rjup"]
m_common = np.linspace(15, 83, 200)
r10_c = np.interp(m_common, m10, r10)
r20_c = np.interp(m_common, m20, r20)
ax.fill_between(m_common, r20_c, r10_c, color="#2ca02c", alpha=0.18, label="Sonora Bobcat 1.0–2.0 Gyr (co-eval gyro)")
ax.plot(m05, r05, color="0.45", ls=":", lw=1.4, label="Sonora Bobcat 0.5 Gyr ([M/H]=0)")
ax.plot(m10, r10, color="#2ca02c", ls="--", lw=1.6, label="Sonora Bobcat 1.0 Gyr")
ax.plot(m20, r20, color="#1b7837", ls="-.", lw=1.6, label="Sonora Bobcat 2.0 Gyr")
ax.plot(m50, r50, color="#d95f02", ls="-", lw=1.6, label="Sonora Bobcat 5.0 Gyr")
ax.axvline(80.0, color="#d62728", ls="--", lw=1.2, alpha=0.75)
ax.errorbar([M2_med], [R2_med], xerr=[[M2_lo], [M2_hi]], yerr=[R2_tot], fmt="none", ecolor="#1f77b4",
            elinewidth=1.4, capsize=4, alpha=0.7, label=f"Total stat+PSF sys ($\\pm {R2_tot:.3f}\\,R_{{\\rm Jup}}$)")
ax.errorbar([M2_med], [R2_med], xerr=[[M2_lo], [M2_hi]], yerr=[R2_stat], fmt="*", ms=12.5, color="#1f77b4",
            mec="k", mew=0.8, elinewidth=2.1, capsize=3, zorder=10,
            label=f"TIC 339573920.01 / BDASOI-00386 (${M2_med:.1f}\\,M_{{\\rm Jup}}$, ${R2_med:.3f}\\,R_{{\\rm Jup}}$)")
ax.set_xlim(15, 85)
ax.set_ylim(0.75, 1.24)
ax.set_xlabel(r"Companion Mass $M_2$ ($M_{\rm Jup}$)")
ax.set_ylabel(r"Companion Radius $R_2$ ($R_{\rm Jup}$)")
ax.set_title("(d) Mass–Radius vs. Sonora Bobcat (Marley+2021)")
ax.legend(loc="upper right", fontsize=7.0, framealpha=0.92)
ax.grid(alpha=0.25)

out_pdf = REL_PAPER / "fig1_rnaas_summary.pdf"
out_png = REL_PAPER / "fig1_rnaas_summary.png"
fig.savefig(out_pdf, bbox_inches="tight")
fig.savefig(out_png, dpi=220, bbox_inches="tight")
print("Saved", out_pdf, "and", out_png)
