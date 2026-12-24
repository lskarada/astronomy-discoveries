# Archival Discovery of a Candidate Gravitationally Lensed `z ≈ 2.5–3` Supernova (`MACS0600-C01`) in MACS J0600.1-2008

**Author:** Lance Skarada (`lance.skarada@gmail.com`)  
**Date:** 2026-12-24 *(initial forensic lock 2026-12-17; live prior-art refreshed 2026-12-24 UTC)*  
**TNS Designation:** `AT 2026xxx` *(pending manual registration)*  
**Coordinates (ICRS):** `06:00:08.575, -20:08:56.97` (`90.035729°, -20.149158°`, `±0.03"`)  
**Public JWST Datasets:** MAST public NIRCam imaging from JWST GO 1567, GO 4573, GO 6796, and GO 6882 (PIs S. Fujimoto & D. Coe)

---

## Summary

Difference imaging of five public JWST/NIRCam epochs covering the bimodal merging galaxy cluster **MACS J0600.1-2008** (`RXC J0600.1-2007`, `z = 0.43`, effective `θ_E = 49.7" ± 5.0"` at `z_s = 2`, Furtak et al. 2024) reveals an uncatalogued, bright, 7-band extragalactic transient (`MACS0600-C01`) located `48.1"` (`48.05"`) from the cluster reference center (`90.0341°, -20.1359°`).

- **Pre-explosion baseline (`2023–2025`):** Undetected in deep `GO 1567` (2023-01-18), `GO 4573` (2024-01-15), and `GO 6882 o024` (2025-11-29) across **`F150W–F444W`** (`F150W > 28.25`, `F200W > 28.41`, `F277W > 28.63`, `F356W > 28.71`, `F410M > 28.32`, `F444W > 28.48 AB` at `3σ_emp`).
  - *Disclosed pre-epoch residuals:* (a) A bright spot near `C01` in the drizzled `GO 4573 F090W` mosaic (`4.64σ_emp`) is confirmed via un-drizzled `_cal` dithers to be a single-frame cosmic ray in dither 4 (`center_dq = 4` [`JUMP_DET`], `peak_px = 283.5σ`, `0/4` dithers `>= 5σ` after DQ masking; dithers 1–3 show `2.36–3.89σ` consistent with the static arc). (b) `GO 6882 o024 F115W` (`2025-11-29`, `mjd = 61008.30`) shows a `4.12σ_emp` (`27.94 ± 0.27 AB`) residual with `2/4` `_cal` dithers `>= 5σ`, exhibiting monotonic decay across the 4 consecutive exposures over `25.5 min` (`8.36 -> 6.04 -> 3.50 -> -0.61σ`) with diffuse `peak_px_snr = 3.0–4.0` (vs `6.8–10.3` for a point source in `o062 F210M`) and simultaneous non-detections in `F150W–F444W`; this behavior points to an instrumental persistence/background decay rather than an early transient onset, though we tabulate it transparently below.
- **Bright 7-band peak (`2026-01-16`, `GO 6796`):** Rises within `<= 48.6` observed days to **`F200W = 25.07 ± 0.04 AB` (`61.1σ_emp`)**, detected across `F115W, F150W, F200W, F277W, F356W, F410M, F444W` (`12.1σ–64.1σ_emp`; earliest timestamp `F410M` at `21:04:28 UTC`) with a clean **`F090W > 28.12 AB`** (`0.77σ_emp`) dropout (`F090W − F200W > +3.05 mag`, observed in visit `010002` at `2026-01-17 05:05 UTC`, `+7.8 hr` after `F410M`; consistent with rest-frame NUV `~2200–2570 Å` Fe-group line blanketing or dust reddening at `z ~ 2.5–3`, analogous to `SN 2023adsy` at `z = 2.903`, rather than a `z > 6` Lyman break since the host knot is detected in `F090W` at `27.25 AB`).
- **Confirmed late-time fade (`2026-12-03`, `GO 6882 o062`, `+321.0 d`):** Cross-filter WCS-aligned host-arc subtraction yields **`F210M = 27.41 ± 0.18 AB`** (`6.17σ_emp` vs `GO 4573 F200W`; `27.20 ± 0.16 AB`, `6.92σ_emp` vs `o024 F200W`), with **`4/4` unsubtracted `NRCB2` `_cal` dithers** at `[9.11, 9.45, 10.36, 12.11σ]` (`peak_px_snr = 6.81–10.32`, `center_dq = 0`; total unsubtracted flux is `~54%` transient + `~46%` static arc, confirming zero cosmic-ray or detector artifact across all 4 frames) — a `+2.34 ± 0.19 mag` fade matching a `z ≈ 2.5` supernova tail (`~92` rest-frame days). Because `F210M − F200W` is a cross-filter subtraction without PSF/color matching, an additional `~0.1–0.2 mag` host-color systematic applies (though a static emission line cannot mimic the `+0.84 mag` excess over the static `F200W` arc). In `F300M`, subtraction against the deeper `GO 1567 F277W` reference yields a **`3σ_emp` upper limit `> 28.31 AB` (`2.69σ_emp`, `0/4` `_cal` dithers `>= 5σ`)** (marginal `3.02σ_emp`, `28.39 ± 0.36 AB` vs shallower `o024 F277W`).
- **Host environment & tentative `z_phot`:** The transient sits on a faint tangential arc (`F200W = 27.59 AB`) `0.54"` NE of an extended SW host knot exhibiting an empirical Balmer/4000Å break from `F115W` (`27.61`) through `F150W` (`26.43`) to `F200W` (`25.92`, flat at `25.92–25.98` through `F444W`), with `F090W` still detected (`27.25`), consistent with **`z_phot ≈ 2.4–3.1`** *(empirical break estimate only; no full SED posterior, and note the static arc directly beneath `C01` is bluer in LW [`F200W = 27.59 -> F356W = 28.80`], either from `[OIII]` or LW annulus oversubtraction from the SW knot `0.54"` away)*. At `z = 2.5` (`DM = 46.55`, `+2.5 log10(1+z) = +1.36`), `F200W = 25.07 AB` corresponds to apparent rest-frame `M_V ≈ −20.12 AB` — implying `~2–3×` magnification for an unextincted peak Type Ia SN, or `~6–20×` for a typical Type II/Ibc core-collapse SN (or post-peak Ia). Detailed cluster lens-model evaluation (`μ(α, δ)` and critical-curve proximity) is needed to determine whether the host arc is strongly/multiply imaged.
- **Prior-art / scoop audit (refreshed live 2026-12-24 UTC):** `0` hits at `MACS0600-C01` in TNS (`300"` cone, HTTP 200; positive control `AT 2023adsy` recovered; the only TNS entry within `300"` is the unrelated `TSST_VENUS_bot` report `AT 2026aobh` at `06:00:19.950, -20:05:30.93`, `260"` away on the same Dec 3, 2026 `F210M` epoch), `0` matching TNS AstroNotes (`MACS J0600`, `MACS0600`, `RXC J0600`, `0600-2007`, `VENUS`), `0` matches on Skydex (all 2,272 entries + open PRs), `0` SIMBAD/Gaia DR4 hits, and `0` arXiv/Zenodo transient reports (full receipts in `gate0_scoop.json`).

---

## Calibrated Difference Photometry (`MACS0600-C01`)

All fluxes were measured after sub-pixel field-star WCS alignment using circular apertures (`r = 0.14"` SW, `0.16"` LW), JDox NIRCam encircled-energy aperture corrections, 120-empty-aperture empirical correlated-noise floors (`cf = 1.46–2.23×`), and a `0.04 mag` systematic error floor in quadrature. *(Note: in LW bands at peak, finite-aperture empirical curve-of-growth magnitudes `mag_ab_cog` are `0.08–0.13 mag` fainter than JDox point-source corrections due to outer wing truncation.)*

| Epoch (UTC) | MJD | Program | Filter | Transient (AB) | `S/N_emp` | `3σ_emp` Limit | Reference / Notes |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `2025-11-29` | `61008.30` | `GO 6882` | `F115W` | `(27.94 ± 0.27)*` | `4.12*` | `28.28` | `*Monotonic 25.5m _cal decay (8.36->-0.61σ); likely artifact` |
| `2025-11-29` | `61008.32` | `GO 6882` | `F150W` | `> 28.25` | `1.10` | `28.25` | `jw01567-o004_t008_nircam_clear-f150w_i2d.fits` |
| `2025-11-29` | `61008.34` | `GO 6882` | `F200W` | `> 28.41` | `-1.03` | `28.41` | `jw04573-o001_t001_nircam_clear-f200w_i2d.fits` |
| `2025-11-29` | `61008.34` | `GO 6882` | `F277W` | `> 28.63` | `-0.08` | `28.63` | `jw01567-o004_t008_nircam_clear-f277w_i2d.fits` |
| `2025-11-29` | `61008.32` | `GO 6882` | `F356W` | `> 28.71` | `-1.43` | `28.71` | `jw01567-o004_t008_nircam_clear-f356w_i2d.fits` |
| `2025-11-29` | `61008.30` | `GO 6882` | `F410M` | `> 28.32` | `0.24` | `28.32` | `Reference epoch (static_snr = 0.24)` |
| `2025-11-29` | `61008.30` | `GO 6882` | `F444W` | `> 28.48` | `-0.92` | `28.48` | `jw01567-o004_t008_nircam_clear-f444w_i2d.fits` |
| `2026-01-16` | `61056.88` | `GO 6796` | `F410M` | `25.62 ± 0.06` | `25.9` | `27.96` | `jw06882-o024_t024_nircam_clear-f410m_i2d.fits` |
| `2026-01-16` | `61056.91` | `GO 6796` | `F115W` | `26.71 ± 0.10` | `12.1` | `28.22` | `jw01567-o004_t008_nircam_clear-f115w_i2d.fits` |
| `2026-01-16` | `61056.91` | `GO 6796` | `F444W` | `25.71 ± 0.05` | `33.5` | `28.33` | `jw01567-o004_t008_nircam_clear-f444w_i2d.fits` |
| `2026-01-16` | `61056.93` | `GO 6796` | `F150W` | `25.70 ± 0.05` | `39.1` | `28.49` | `jw01567-o004_t008_nircam_clear-f150w_i2d.fits` |
| `2026-01-16` | `61056.93` | `GO 6796` | `F356W` | `25.52 ± 0.04` | `64.1` | `28.84` | `jw01567-o004_t008_nircam_clear-f356w_i2d.fits` |
| `2026-01-16` | `61056.96` | `GO 6796` | `F200W` | `25.07 ± 0.04` | `61.1` | `28.34` | `jw04573-o001_t001_nircam_clear-f200w_i2d.fits` |
| `2026-01-16` | `61056.96` | `GO 6796` | `F277W` | `25.18 ± 0.04` | `57.3` | `28.38` | `jw01567-o004_t008_nircam_clear-f277w_i2d.fits` |
| `2026-01-17` | `61057.21` | `GO 6796` | `F090W` | `> 28.12` | `0.77` | `28.12` | `jw06882-o024_t024_nircam_clear-f090w_i2d.fits (visit 010002)` |
| `2026-12-03` | `61377.94` | `GO 6882` | `F210M` | `27.41 ± 0.18` | `6.17` | `28.19` | `Cross-filter vs GO 4573 F200W (4/4 unsub _cal); ~0.1-0.2m sys` |
| `2026-12-03` | `61377.94` | `GO 6882` | `F300M` | `> 28.31` | `2.69` | `28.31` | `Cross-filter vs deep GO 1567 F277W (3.02σ vs shallower o024)` |

---

## Reproduction

All raw FITS files are publicly hosted on AWS S3 (`s3://stpubdata/jwst/public/`) and MAST. Forensic measurement outputs, un-drizzled `_cal` dither logs, and fail-closed archive scoop records are archived in `p1_macs0600_forensic_closure.json` and `s1d_final_referee_closure.json`, with visual panels in `figures/macs0600_c01_discovery_plate.png` and `figures/p1_macs0600_c01_forensic_closure.png`. *(Note: a fainter secondary candidate `MACS0600-C03` at `90.015365°, -20.138379°` is held back from TNS registration pending full LW `_cal`, `o024 F115W`, and `o062` verification.)*
