# TIC 339573920 b (`Gaia-BDASOI-00386 b`)

**Candidate room-temperature, 74.156-day transiting brown dwarf in a gyrochronology-dated wide binary.**

- **Gaia DR4 / DR3 Source ID:** `3727609748355971584` (`Gaia-BDASOI-00386`)
- **TIC ID:** `339573920` (J2000 `13:56:22.84 +11:47:36.51`, `T = 11.868 ± 0.006`, `V = 13.02`, `G = 12.667`, `d = 115.13 ± 0.12 pc`)
- **Wide Binary Partner:** `TYC 903-367-1` (`TIC 339573918`, Gaia DR4 `3727589231297376128`, `WDS 13563+1148` / El-Badry, Rix & Heintz 2021; `45.54"` = `5,243 AU` projected)
- **ExoFOP-TESS:** https://exofop.ipac.caltech.edu/tess/target.php?id=339573920

![Summary 4-Panel Discovery Figure](figures/fig1_rnaas_summary.png)

---

## Key Converged Parameters (`48` walkers × `44,000` steps; `max Split-Rhat = 1.0074`, `min N/tau = 127.7`)

| Parameter | Value | Parameter | Value |
| :--- | :---: | :--- | :---: |
| Mid-transit `t0_S50` (`BJD_TDB`) | `2459677.12571 ± 0.00078` | Orbital period `P` | `74.15635 ± 0.00021 d` (`±18 s`) |
| Radius ratio `R2 / R1` | `0.1549 ± 0.0028` (stat) / `± 0.0057` (tot) | Central LD depth | `28,295 ppm` (`2.83%`; core `2.72%` S50 / `2.67%` S23) |
| Duration `T14`, `T23` | `5.28 (+0.11/-0.10) h`, `3.67 (+0.12/-0.15) h` | Combined transit LC SNR | **`79.5`** (`73.5` S50, `30.3` pre-step S23) |
| Impact parameter `b`, inclination `i` | `0.37 (+0.11/-0.19)`, `89.76 (+0.12/-0.07)°` | Eccentricity `e`, `ω₁` | `0.144 (+0.056/-0.051)`, `112.9° (+17.9/-12.3)` |
| Host SpT, `T_eff`, `[Fe/H]` | `K7V` (LAMOST DR7), `4230 ± 120 K`, `0.00 to +0.25` | Host `M1`, `R1` | `0.641 ± 0.039 M_sun`, `0.640 ± 0.034 R_sun` |
| **Companion Mass `M2` (Joint)** | **`50.6 (+4.5 / -3.9) M_Jup`** (`100% < 80`) | **Companion Radius `R2`** | **`0.965 ± 0.057` (stat) / `± 0.065` (tot) `R_Jup`** |
| Astrometry-only / RV-only / `a0_h3` | `51.5 ± 3.6` / `48.5 ± 10.9` / `46.4 ± 3.9 M_Jup` | **Equilibrium Temp `T_eq`** | **`295 ± 10 K`** (`S = 1.27 +0.18/-0.16 S_earth`) |
| Exact `z → -z` `Ω`-flip rejection | **`6.2σ`** (free jitter) / **`11.2σ`** (zero jitter) | Co-eval gyro age (`TYC 903`) | **`~1.0–2.0 Gyr`** (`P_rot = 13.5–14.0 d`) |
| Unassociated BEB FPP (non-circular) | **`< 10⁻⁸`** | Cooling-track agreement | **`+0.9 to +1.7σ`** vs. Marley+2021 Sonora Bobcat |

---

## Multi-Archive Verification Summary
- **Novelty (Verified Live 2026-12-12):** `0` prior entries in ExoFOP-TESS, NASA Exoplanet Archive, SIMBAD, VizieR (`VSX`, `TESS-EB`, `SB9`, Gaia DR3 EB/NSS), Gaia DR4 `vari_planetary_transit`/`vari_eclipsing_binary`, or full text of `arXiv:2612.06171` (Ségransan+2026).
- **TESS S23 & S50:** Corner-sky (`x ≤ 1, y ≤ 1`), fixed-pedestal (`c0 = 0`) Moffat PSF deblending anchored to TICv8.2 (`FR = 0.2120`), strictly excluding S23 post-focus-step cadences (`t ≥ 1936.14`), yields flat residuals (`1.64 ppt` S50, `2.18 ppt` S23) and on-target WCS difference-image centroids (`0.7" ± 1.8"` S50, `1.8" ± 2.8"` S23 — `>15σ` off `TYC 903-367-1`). MAST confirms S23 & S50 are the only TESS sectors through 2026.
- **Gaia DR4 Astrometry & 27 Raw RVS Epochs:** Fitting the single `74.16 d` orbit collapses Gaia DR3 `RUWE = 1.300` to DR4 `astrometric_gof_al = -0.202` (`ipd_frac_multi_peak = 0`). The 27 RVS velocities detect orbital reflex motion (`3.9σ` free jitter / `5.5σ` zero jitter), reject the sky-invariant `z → -z` `Ω`-flip (`6.2σ` free jitter / `11.2σ` zero jitter; 27-point LOO `5.9–6.6σ`; `outlier_status = 8` at `z = -0.06` has zero impact), and show no 5-yr drift (`-0.51 ± 0.37 km/s/yr`).
- **LAMOST DR7 Ground Spectra & 68-Yr Archival Imaging:** Two archival LAMOST DR7 optical spectra (`2014-03-26`, `SNR_i = 99`; `2018-01-05`, `SNR_i = 59`) independently confirm a `K7` dwarf (`DD-Payne log g = 4.78 ± 0.07`). SDSS DR16 & Pan-STARRS1 rule out any source between `1"` and `23.2"` down to `r = 22.0` (`< 0.02%` flux); 1954 POSS1 (`4.0"` proper-motion shift) rules out bright `R < 15` background stars. Palomar ZTF (`130` clean `zg`/`zr` epochs in secondary fields), PS1 (`63` epochs), and Gaia DR4 photometry (`57` epochs) had `0` exposures inside transit.

## Upcoming Geocentric UTC Full-Transit Windows (`±8–9 min`, `~28 mmag`)
- **2027-05-05 12:41 UTC** (`±7.9 min`) — **FULL at Siding Spring Observatory (Australia)**; partial Hawaii/East Asia
- **2028-02-26 03:43 UTC** (`±9.1 min`) — **FULL at La Palma (Canary Islands)**
- **2028-05-10 07:27 UTC** (`±9.4 min`) — **FULL at KPNO & McDonald (US Southwest)**

## Honest Follow-Up Requirements (Candidate Status)
1. **High-resolution speckle / AO imaging** to exclude an unresolved `< 1"` M-dwarf tertiary (which could dilute `R2` by `~4–8%`).
2. **5–8 moderate-precision ground spectra (`V = 13.02`, `K1 = 3.18 km/s`)** to pin host `[Fe/H]`, `e`, and `TYC 903-367-1`'s high-res `v sin i` (ruling out a `27.1 d` double-dip harmonic).

## Repository Contents
- [`scripts/`](scripts/) — Audited Moffat PSF + 9-band SED + converged MCMC script (`step3_joint_mcmc_and_sed.py`), multi-archive precovery & FPP scripts (`step4_fetch_precovery.py`, `step4_precovery_and_fpp.py`), and RNAAS composite figure builder (`make_rnaas_figure.py`).
- [`results/`](results/) — Complete converged posterior & archival FPP JSON outputs.
- [`figures/`](figures/) — Diagnostic Figs 1–5, RNAAS 4-panel composite figure, real DSS2+PS1 sky portrait, and labeled NASA/JPL-style artist's concept.
- [`exofop_ctoi.csv`](exofop_ctoi.csv) — Ready-to-upload ExoFOP-TESS CTOI CSV row.
