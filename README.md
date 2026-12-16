# Archival Astronomy — Lance Skarada (`lskarada/astronomy-discoveries`)

**Live Verification Site:** https://lskarada.github.io/astronomy-discoveries/

Independent archival research notes searching public CFHT/CADC, NOIRLab DECam, ESA Gaia DR4, NASA TESS, ESO VLT/UVES, LAMOST, SkyMapper, ZTF, SDSS, Pan-STARRS1, and DSS2/POSS1 data for uncatalogued outer Solar System bodies, unflagged transits, and hierarchical multi-star architectures.

Every entry is published as an open, reproducible archival note with explicit epistemic status, exact prior-catalog credit, reproducible scripts, and SHA-256 artifact manifests (`verification_manifest.json`).

---

## Catalogue

| # | Object | Type | Status | Key Evidence | Dossier |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **4** | **LSDD002** (`CFHT T14 · 17BC08 + 21AD95` · MPC Sub `2026-12-16T22:04:57.307_0000CQ9q`) | **2-Opposition Inner Classical Kuiper Belt Object** (`a = 38.7934 AU`, `q = 36.5368 AU`, `e = 0.0582`, `i = 6.454°`, `P = 241.6 yr`, `H_r = 8.01`, `D ≈ 66–148 km`) | **`TIER-0-NOVEL`** · **`3.553-yr` orbit locked** · MPC `T14` submitted (WAMO `18/18`, `0` faults; pending archival verification) | `18` CFHT 3.6m detections across `11` nights & `2` oppositions (`2017–2018` + `2021`; `1,297.67 d`), 12-term Gaia DR3 plates, 8-planet N-body `RMS = 0.0794″` (`χ²/ν = 0.87`), 11-fold LONO median `0.062″`, `0` MPC/JPL/SkyBoT/ITF hits | [Web Dossier](https://lskarada.github.io/astronomy-discoveries/lsdd002/) · [`discoveries/lsdd002/`](discoveries/lsdd002/) |
| **3** | **LSDD003** (`CFHT T14 · 21AD95` · MPC Sub `2026-12-16T22:06:24.490_0000CQ9x`) | High-inclination Kuiper Belt Object (`r = 36.39 ± 0.3 AU`, `i = 23.60°`, `H_r = 8.04`, `D ≈ 65–146 km`) | **`TIER-0-NOVEL`** · MPC `T14` submitted (WAMO `14/14`, `0` faults; pending archival verification) | `14` CFHT 3.6m detections across `5` nights (`21.01 d`), `1.57–1.77″` Night-1 motion, 12-term Gaia DR3 plates (`0.007″–0.032″`), 8-planet N-body `RMS = 0.055″` (`χ²/ν = 0.53`), `0` MPC/JPL/SkyBoT/ITF hits | [Web Dossier](https://lskarada.github.io/astronomy-discoveries/lsdd003/) · [`discoveries/lsdd003/`](discoveries/lsdd003/) |
| **2** | **TIC 175605295** (`Gaia DR4 5538434274654186880` / `GES J07470917-3859003`) | Compact `559.9 d` edge-on hierarchical multiple (candidate `(2+2)` quadruple; dynamical link of Gaia DR4's unlinked `5.5 d` EB + `558.8 d` orbital rows & Merle+2017 SB3) | Archival `559 d` multiple · Candidate `(2+2)` quadruple · Unrefereed | Gaia DR4 `31.1σ` 3D orbit (`88.1°`), 7 TESS sectors (`2019–2026`, ETV RMS `2.62 → 0.65 min`, 3-body apsidal precession), S88 `24.7%` extra eclipse (`0.11″` stat; `~13–14σ` off NB w/ `~1″` floor), S109–S110 non-detection across `Conj B`, Merle+2017 VLT/UVES SB3 | [Web Dossier](https://lskarada.github.io/astronomy-discoveries/tic-175605295/) · [`discoveries/tic-175605295/`](discoveries/tic-175605295/) |
| **1** | **TIC 339573920.01** (`Gaia-BDASOI-00386`) | First TESS transit detection of Gaia DR4 brown dwarf candidate (`74.156 d`, `50.6 M_Jup`, `0.965 R_Jup`; weakly irradiated `T_eq,irr ≈ 295 K`, internal `T_eff ~ 1,200–1,460 K`) | Archival candidate · Unrefereed | TESS S23+S50 transits (`SNR 79.5`), Gaia DR4 astrometry (`Ségransan+2026`) + 27 RVS (`3.9σ` det / `6.2σ` `Ω`-flip), 2 LAMOST K7 spectra, SDSS/PS1/POSS1, wide-binary age `~1–2 Gyr` | [Web Dossier](https://lskarada.github.io/astronomy-discoveries/tic-339573920b/) · [`discoveries/tic-339573920b/`](discoveries/tic-339573920b/) |

---

## Author & Provenance
- **Author:** Lance Skarada (`lance.skarada@gmail.com`) — independent personal project (no institutional affiliation claimed).
- **Transparency:** Analysis code, cross-archive checks, and figures were developed with AI coding assistants under human direction and verified directly against raw public archive files and SHA-256 source manifests. All entries include explicit prior-catalog credit, calibrated scope caveats, and reproducible source code.
