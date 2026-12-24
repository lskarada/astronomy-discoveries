# TIC 339573920.01 (Transiting `Gaia-BDASOI-00386`)

**First TESS transit detection and joint characterization of the ESA Gaia DR4 astrometric/RVS brown dwarf candidate `Gaia-BDASOI-00386` (Ségransan et al. 2026): a weakly irradiated, 74.156-day transiting brown dwarf candidate in a wide binary.**

- **Prior Catalog Discovery:** `Gaia-BDASOI-00386` (ESA Gaia DR4 Tier-1 astrometric+RVS brown dwarf candidate, `strict_sample = True`, `gold_sample = False`; Ségransan et al. 2026, `arXiv:2612.06171`).
- **New Contribution:** Previously unflagged NASA TESS S23+S50 transits (`TIC 339573920.01`, provisional candidate designation), tightening `P` by ~650×, measuring radius (`0.965 R_Jup`), breaking the astrometric nodal ambiguity, and linking the wide binary `WDS 13563+1148` to a cooling-track age test.
- **Gaia DR4 / DR3 Source ID:** `3727609748355971584` · **TIC ID:** `339573920` (`13:56:22.84 +11:47:36.51`, `T = 11.868 ± 0.006`, `V = 13.02`, `G = 12.667`, `d = 115.13 ± 0.12 pc`)
- **Wide Binary Partner:** `TYC 903-367-1` (`TIC 339573918`, Gaia DR4 `3727589231297376128`, `WDS 13563+1148` / El-Badry, Rix & Heintz 2021; `45.54"` = `5,243 AU` projected)
- **ExoFOP-TESS:** https://exofop.ipac.caltech.edu/tess/target.php?id=339573920

![Summary 4-Panel Discovery Figure](figures/fig1_rnaas_summary.png)


> **Independent Confirmation Note (2026-12-23):** Ten days after this archival note was posted (2026-12-13), Thomas, Lendl & Ségransan (2026, `arXiv:2612.39110`) independently published `Gaia-15 B b` (`Gaia-BDASOI-00386` / `TIC 339573920 b`) with `M2 = 51.1 ± 3.1 M_Jup`, `R2 = 0.98 ± 0.06 R_Jup`, and `1.4 ± 0.4 Gyr` gyrochronology age (consistent with the values below), plus a single-transit sub-Saturn candidate on the wide binary primary `Gaia-15 A` (`TYC 903-367-1`).

---

## Key Joint Posterior Parameters (`48` walkers × `44,000` steps; `max Split-Rhat = 1.0074`, `min N/tau = 127.7`)

| Parameter | Value | Parameter | Value |
| :--- | :---: | :--- | :---: |
| Mid-transit `t0_S50` (`BJD_TDB`) | `2459677.12571 ± 0.00078` | Orbital period `P` | `74.15635 ± 0.00021 d` (`±18 s`) |
| Radius ratio `R2 / R1` | `0.1549 ± 0.0028` (stat) / `± 0.0057` (tot) | Central LD depth | `28,300 ± 2,100 ppm` (`2.83%`; core `2.72%` S50 / `2.67%` S23) |
| Duration `T14`, `T23` | `5.28 (+0.11/-0.10) h`, `3.67 (+0.12/-0.15) h` | Matched-filter transit LC SNR | **`79.5`** (`73.5` S50, `30.3` pre-step S23) |
| Impact parameter `b`, inclination `i` | `0.37 (+0.11/-0.19)`, `89.76 (+0.12/-0.07)°` | Eccentricity `e`, `ω₁` | `0.144 (+0.056/-0.051)` (`<3σ` from 0), `112.9° (+17.9/-12.3)` |
| Host SpT, `T_eff`, `[Fe/H]` | `K7V` (LAMOST DR7), `4230 ± 120 K`, `0.00 to +0.25` | Host `M1`, `R1` | `0.641 ± 0.039 M_sun`, `0.640 ± 0.034 R_sun` |
| **Companion Mass `M2` (Joint)** | **`50.6 (+4.5 / -3.9) M_Jup`** (`100% < 80`) | **Companion Radius `R2`** | **`0.965 ± 0.057` (stat) / `± 0.064` (tot) `R_Jup`** |
| Astrometry-only / RV-only / `a0_h3` | `51.5 ± 3.6` / `48.5 ± 10.9` / `46.4 ± 3.9 M_Jup` | **Internal `T_eff` (1–2 Gyr)** | **`~1,200–1,460 K`** (weakly irradiated: `T_eq,irr ≈ 295 K`, `1.27 S_earth`) |
| Gaia RVS (free jitter, 27 epochs) | **`3.9σ` orbital det · `6.2σ` `Ω`-flip rej.** | Co-eval gyro age (`TYC 903`) | **`~1.0–2.0 Gyr`** (`P_rot = 13.5–14.0 d`) |
| Sonora Bobcat `[M/H]=0` offset | **`+0.9 to +1.7σ`** (1.0–2.0 Gyr) | Unassociated BEB chance prob | **`≪ 10⁻⁶`** (sky density + Gaia period/phase lock) |

---

## Multi-Archive Verification Summary
- **Transit Novelty (Verified Live 2026-12-12):** Zero prior transit/variable entries in ExoFOP-TESS, NASA Exoplanet Archive, SIMBAD, VizieR (`VSX`, `TESS-EB`, `DR3-EB`, `SB9`), or Gaia DR4 `vari_planetary_transit`/`vari_eclipsing_binary`. Prior catalog entry is ESA Gaia DR4's astrometric+RVS brown dwarf candidate `Gaia-BDASOI-00386` (Ségransan et al. 2026, `arXiv:2612.06171`).
- **TESS S23 & S50 (and Period Alias Resolution):** Corner-sky (`x ≤ 1, y ≤ 1`), fixed-pedestal (`c0 = 0`) Moffat PSF deblending anchored to TICv8.2 (`FR = 0.2120`), strictly excluding S23 post-focus-step cadences (`t ≥ 1936.14`), yields flat residuals (`1.64 ppt` S50, `2.18 ppt` S23) and on-target WCS difference-image centroids (`0.7" ± 1.8"` S50, `1.8" ± 2.8"` S23 — `>15σ` off `TYC 903-367-1`). TESS alone does not exclude `P/2 = 37.08 d` or `P/3 = 24.72 d`; Gaia DR4 astrometry (`74.02 ± 0.14 d`) + 27 RVS epochs (`74.13 ± 0.17 d`) uniquely lock `P = 74.15635 d`.
- **Gaia DR4 Astrometry & 27 Raw RVS Epochs:** Fitting the `74.16 d` orbit collapses Gaia DR3 `RUWE = 1.300` to DR4 `astrometric_gof_al = -0.202` (`ipd_frac_multi_peak = 0`). Gaia flags `strict_sample = True`, `gold_sample = False` due to a `2.1σ` 3rd-harmonic scan-angle term (`a0_h3` mass `46.4 ± 3.9 M_Jup`, agreeing with RV-only `48.5 ± 10.9 M_Jup`). The 27 RVS velocities detect orbital reflex motion (`3.9σ` free jitter), reject the sky-invariant `z → -z` `Ω`-flip (`6.2σ` free jitter; `6.1σ` exact `df=25` Student-t; 27-point LOO `5.9–6.6σ`), and show no 5-yr drift (`-0.51 ± 0.37 km/s/yr`). Together with the single-star CMD locus and `2.83%` transit depth, this rules out a twin-star binary or white dwarf.
- **LAMOST DR7 Ground Spectra & 68-Yr Archival Imaging:** Two archival LAMOST DR7 spectra (`2014-03-26`, `SNR_i = 99`; `2018-01-05`, `SNR_i = 59`) confirm a `K7` dwarf (`DD-Payne log g = 4.78 ± 0.07`). SDSS DR16 & Pan-STARRS1 rule out any neighbor between `1"` and `23.2"` down to `r = 22.0` (`< 0.02%` flux); 1954 POSS1 (`4.0"` proper-motion shift) rules out bright `R < 15` background stars.

## Upcoming Geocentric UTC Full-Transit Windows (`±8–9 min`, `~28 mmag`)
- **2027-05-05 12:41 UTC** (`±7.9 min`) — **FULL at Siding Spring Observatory (Australia)**; partial Hawaii/East Asia
- **2028-02-26 03:43 UTC** (`±9.1 min`) — **FULL at La Palma (Canary Islands)**; partial SAAO
- **2028-05-10 07:27 UTC** (`±9.4 min`) — **FULL at KPNO & McDonald (US Southwest)**; partial Hawaii

## Honest Follow-Up Requirements (Candidate Status)
1. **High-resolution `< 1"` speckle / AO imaging** to exclude an unresolved M-dwarf tertiary (third-light dilution would bias observed `R2` low by `~4–8%`).
2. **5–8 moderate-precision ground spectra (`V = 13.02`, `K1 = 3.18 km/s`)** to pin host `[Fe/H]` and eccentricity, plus **Ca II H&K / Li I spectroscopy** of the `V = 10.9` wide partner `TYC 903-367-1` to test the `1–2 Gyr` gyrochronology age against a `27.1 d` double-dip harmonic.
