# Gaia DR4 6066500366279445504: A 229-Day, 3.69-Mag Dust Occultation and Simultaneous Transient 4.6 μm Hot-Dust Excess on a Rapidly Rotating Solar-Type Star

**Author:** Lance Skarada (`lance.skarada@gmail.com`, Independent)  
**Date:** December 17, 2026  
**Identifiers:** `Gaia DR4 6066500366279445504` | `2MASS 13140263-5616533` | `WISEA J131402.60-561653.5` | `VSX OID 5075886` *(DR3 `ROT` auto-import; revision pending)*  
**Coordinates:** J2000.0 `13h 14m 02.63s, -56° 16' 53.4"` (`198.510968°, -56.281498°`) · Gaia DR4 (J2017.5) `198.510918°, -56.281502°` · Galactic `l = 306.09°, b = +6.45°`  
**Status:** Open archival verification note (externally unrefereed; AAVSO VSX revision staged).

---

## 1. Summary

In a full-sky (`48/48` HEALPix shards, `403,061,676` sources) search of ESA **Gaia DR4** `vari_summary` for non-periodic deep dimming events (which blindly recovered the Dec 2026 M-dwarf dusty-disk eclipser `Gaia DR4 420785642573832576`, Wolk & Guillochon `arXiv:2612.21476`), we identified a previously unreported, deep, structured dust occultation accompanied by a simultaneous transient warm-dust mid-infrared excess on **`Gaia DR4 6066500366279445504`**.

Between **January and September 2017** (`MJD 57777.36–58006.62`, `229.3 days`), this quiescently bare-photosphere (`W1 - W2 = -0.04` to `-0.08`), rapidly rotating (`P_rot = 2.9341 d`) solar-type star (`Teff_XP = 5643 K`, Gaia DR4 `d = 1.29 ± 0.05 kpc`) underwent a **double-dipped optical dimming** reaching `ΔG = 3.69 mag` (`G = 20.10`, single-transit minimum, `SNR = 48.0`) in January 2017 and `ΔG = 1.98 mag` (`G = 18.39`, multi-transit + `BP/RP` reddening `Δ(BP-RP) = +0.92 mag`) in July 2017 across `8` independent scans (`0` rejected points). Across **10 years (`22` visits, `285` strict-gold frames)** of NASA **NEOWISE-R** monitoring, the **only two visits** showing significant mid-IR anomalies fall inside this exact 2017 eclipse window:

1. **February 2, 2017 (`MJD 57786.19`, `8.8 d` after optical minimum):** `W1 (3.4 μm)` dimmed by `+0.206 mag` (`13.352 → 13.558`, Welch `t = +10.49`, `p = 9.4 × 10⁻⁷`) while `W2 (4.6 μm)` brightened by `-0.291 mag` (`13.390 → 13.099`), shifting `W1 - W2` from `-0.04` to `+0.46`.
2. **July 17, 2017 (`MJD 57951.34–57952.45`, starting `11 hr` after the second Gaia optical minimum):** `W2 (4.6 μm)` brightened by `-0.531 mag` in linear-flux coadd (`-0.572 mag` frame median, `12.852`, Welch `p = 2.3 × 10⁻⁶`, Mann-Whitney `p = 1.3 × 10⁻⁷`) while `W1` evolved rapidly across `17 hr` (`13.03 → 13.43 → 13.91` on `qf = 5` frames while three nearby field controls remained flat to `≤ 0.08 mag`).
3. **By January 2018 (`MJD 58150`, `< 198 d` later) through July 2024 (`14` consecutive visits):** Both optical (`Gaia DR4` + `SkyMapper DR4`) and mid-IR (`W1`, `W2`) returned completely to bare-photosphere quiescence (`W1 - W2 = -0.06`).

---

## 2. Host Properties & Physical Interpretation

| Property | Value | Source |
|---|---|---|
| Quiescent `G`, `BP - RP` | `16.409 mag` (`MAD = 0.038`), `1.651 mag` | Gaia DR4 `EPOCH_PHOTOMETRY` (`162` clean pts, `0` rejected) |
| Parallax / Distance | `0.7778 ± 0.0322 mas` (`24.2σ`), **`d = 1.29 ± 0.05 kpc`** | Gaia DR4 `gaia_source` |
| Proper motion / `v_tan` | `pm = 5.680 mas/yr` (`v_tan ≈ 34.6 km/s`) | Gaia DR4 `gaia_source` |
| Astrometric quality | `RUWE = 0.990`, `ipd_gof_harmonic_amplitude = 0.020`, `ipd_frac_multi_peak = 0` | Gaia DR4 `gaia_source` |
| Stellar parameters | `Teff = 5643 K`, `E(BP-RP) ≈ 0.80`, `M_G,0 ≈ 4.1–4.3` | Gaia DR4 `ap_xp` |
| Rotation period | `P_rot = 2.9341 d` (out-of-eclipse Lomb-Scargle `FAP < 10⁻⁶`, `ΔG_spot ≈ 0.16 mag`) | Gaia DR4 (`143` out-of-eclipse pts) |
| Quiescent AllWISE SED | `W1 = 13.320`, `W2 = 13.401` (`W1 - W2 = -0.081`), `W3 = 11.943 ± 0.209` (`SNR = 5.2`, `W2 - W3 = +1.46 ± 0.21`) | AllWISE (`II/328/allwise`) |

**Physical interpretation & explicit caveats:** Simultaneous `4.6 μm` thermal brightening (`T_dust ≈ 500–700 K` in Jan 2017; `900–1200 K` near silicate sublimation in Jul 2017, `r ≈ 0.05–0.10 AU`) and `< 198 d` clearing rule out a cold outer (`≳ 1–5 AU`) ring/disk transit and point coherently to a **transient inner-system hot-dust infall or planetesimal/debris disruption event** near `0.05–0.2 AU`. Rapid rotation, solar-type temperature, slight elevation above ZAMS, and a `5.2σ` `12 μm` outer excess are consistent with a `~10–50 Myr` solar-type star, **but without a Li I `6708 Å` spectrum or radial velocities, a tidally synchronized `P = 2.93 d` active close binary (RS CVn) cannot yet be excluded**.

---

## 3. Control & Prior-Art Audit (Dec 17–18, 2026)

- **Three nearby matched NEOWISE controls** (including `J131402.54-561726.1` at `32.8"`): all flat to `≤ 0.011 mag` in Jan 2017, `≤ 0.031 mag` in Jul 2017, and `≤ 0.08 mag` on late-July `qf = 5` frames.
- **Both Gaia neighbors within `5"`** (`3.23"` `G = 18.56`, `166` transits, `MAD = 0.014`; `3.70"` `G = 20.67`, `79` transits, `MAD = 0.051`) are completely constant across 2014–2020.
- **Prior-art checks (fail-closed):** `SIMBAD (15") = 0`, `TNS (60") = 0` (`HTTP 200`, `AT 2023adsy` positive control recovered), **official ESA `gaiadr4.science_alerts` (`10,856` rows) & `gaiadr3.science_alerts` = `0`** (`Gaia17bpp` positive control recovered), `ASAS-SN Variable Stars = 0`, `arXiv = 0`. AAVSO VSX (`OID 5075886`) contains only an automated Gaia DR3 `vari_rotation_modulation` (`ROT`, `P = 2.90828 d`, `16.32–17.48 G`) import that clipped the 2017 eclipse onset into `outliers_time` and missed both the `229 d` occultation and the NEOWISE `W2` excess.
