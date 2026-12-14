#!/usr/bin/env python3
"""
Step 3A Network Fetcher for TIC 175605295:
1. Download raw 11x11 TESScut FFI cutouts for ALL 7 sectors (7, 8, 34, 35, 88, 109, 110) — skips existing!
2. Query VizieR CfA for ALL Gaia DR3 neighbors within 90" (exact WCS positions & G/RP mags for Moffat PSF!).
3. Query VizieR CfA for complete multi-band SED photometry (SkyMapper DR4, APASS, 2MASS, AllWISE, Gaia DR3, TIC v8.2,
   GALEX, VISTA/VHS if available) + exact Gaia-ESO DR5 spectroscopic row (all columns!).
4. Check DSS2 / SkyMapper optical postage stamp image URL for real-sky portrait!
5. Save everything cleanly under `data/tic175605295/`.
"""

from __future__ import annotations

import io
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from astro_lib.archives import make_session, vizier_cfa

RA = 116.78818801513893
DEC = -38.983410617059164
SECTORS = [7, 8, 34, 35, 88, 109, 110]
SRC_CACHE = ROOT / "data" / "launch2" / "tic175605295"
OUT_DIR = ROOT / "data" / "tic175605295"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    s = make_session()

    # Copy already-cached Gaia DR4 tables + S88/S109/S110 TESScut into canonical data/tic175605295/
    for fn in [
        "gaia_source.parquet",
        "nss_two_body_orbit.parquet",
        "nss_masses.parquet",
        "epoch_rvs.parquet",
        "epoch_photometry.parquet",
        "tesscut_s88.fits",
        "tesscut_s109.fits",
        "tesscut_s110.fits",
    ]:
        src = SRC_CACHE / fn
        dst = OUT_DIR / fn
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            print(f"  Copied {fn} -> {dst}")

    # 1. Download missing TESScut 11x11 cutouts for Sectors 7, 8, 34, 35
    print("\n=== 1. DOWNLOADING RAW 11x11 TESSCUT CUTOUTS FOR ALL 7 SECTORS ===")
    for sec in SECTORS:
        fp = OUT_DIR / f"tesscut_s{sec}.fits"
        if fp.exists():
            print(f"  Sector {sec:3d}: cached ({fp.stat().st_size / 1e6:.2f} MB)")
            continue
        print(f"  Sector {sec:3d}: downloading...", flush=True)
        r = s.get(
            "https://mast.stsci.edu/tesscut/api/v0.1/astrocut",
            params={"ra": RA, "dec": DEC, "y": 11, "x": 11, "sector": sec},
            timeout=180,
        )
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            fn = [n for n in zf.namelist() if n.endswith(".fits")][0]
            fp.write_bytes(zf.read(fn))
        print(f"  Sector {sec:3d}: saved ({fp.stat().st_size / 1e6:.2f} MB)", flush=True)

    # 2. Query ALL Gaia DR3 neighbors within 120" (for exact Moffat PSF multi-star deblending!)
    print("\n=== 2. QUERYING GAIA NEIGHBORS WITHIN 120\" ===")
    nbs = vizier_cfa(s, "I/355/gaiadr3", RA, DEC, radius_arcsec=120.0, all_cols=False, max_rows=300)
    nb_rows = []
    for nr in nbs:
        try:
            ra_n = float(nr["RA_ICRS"])
            dec_n = float(nr["DE_ICRS"])
            gm = float(nr.get("Gmag", "nan"))
            rp = float(nr.get("RPmag", "nan")) if str(nr.get("RPmag", "")).strip() not in ("", "---") else np.nan
            bp = float(nr.get("BPmag", "nan")) if str(nr.get("BPmag", "")).strip() not in ("", "---") else np.nan
            plx = float(nr.get("Plx", "nan")) if str(nr.get("Plx", "")).strip() not in ("", "---") else np.nan
            pmra = float(nr.get("pmRA", "nan")) if str(nr.get("pmRA", "")).strip() not in ("", "---") else np.nan
            pmde = float(nr.get("pmDE", "nan")) if str(nr.get("pmDE", "")).strip() not in ("", "---") else np.nan
            sep = float(np.hypot((ra_n - RA) * np.cos(np.deg2rad(DEC)) * 3600.0, (dec_n - DEC) * 3600.0))
            nb_rows.append({
                "source_id": str(nr.get("Source", "")),
                "ra": ra_n, "dec": dec_n, "sep_arcsec": sep,
                "Gmag": gm, "BPmag": bp, "RPmag": rp,
                "plx": plx, "pmra": pmra, "pmdec": pmde,
            })
        except Exception:
            continue
    df_nb = pd.DataFrame(nb_rows).sort_values("sep_arcsec").reset_index(drop=True)
    df_nb.to_parquet(OUT_DIR / "gaia_neighbors_120arcsec.parquet", index=False)
    print(f"  Saved {len(df_nb)} Gaia neighbors (<120\"). Brightest/closest 15:")
    bright = df_nb[(df_nb["sep_arcsec"] < 90.0) & (df_nb["Gmag"] < 15.5)]
    print(bright.head(15).to_string(index=False))

    # 3. Query multi-band archival photometry & full Gaia-ESO DR5 row!
    print("\n=== 3. MULTI-BAND SED & GAIA-ESO DR5 SPECTROSCOPY ===")
    arch = {}
    for key, cat in [
        ("gaia_eso_dr5", "J/A+A/676/A129"),
        ("skymapper_dr4", "II/379/smssdr4"),
        ("skymapper_dr2", "II/358/smss"),
        ("twomass", "II/246/out"),
        ("allwise", "II/328/allwise"),
        ("tic82", "IV/39/tic82"),
        ("vhs_dr5", "II/367/vhs_dr5"),
        ("galex", "II/335/galex_ais"),
        ("tycho2", "I/259/tyc2"),
        ("ucac4", "I/322A/out"),
    ]:
        try:
            rows = vizier_cfa(s, cat, RA, DEC, radius_arcsec=5.0, all_cols=True, max_rows=3)
            arch[key] = rows[0] if rows else {}
            print(f"  {key:16s} ({cat:16s}): {len(rows)} rows")
        except Exception as e:
            arch[key] = {}
            print(f"  {key:16s} err: {e}")

    (OUT_DIR / "archival_catalogs.json").write_text(json.dumps(arch, indent=2))
    print(f"  Saved {OUT_DIR / 'archival_catalogs.json'}")

    # 4. Download DSS2 Red & Blue FITS postage stamps (5'x5') for our Real-Sky Archival Portrait!
    print("\n=== 4. DOWNLOADING DSS2 SKY POSTAGE STAMP (FOR REAL-SKY PORTRAIT) ===")
    for band, survey in [("red", "poss2ukstu_red"), ("blue", "poss2ukstu_blue"), ("ir", "poss2ukstu_ir")]:
        fp = OUT_DIR / f"dss2_{band}.fits"
        if fp.exists():
            print(f"  DSS2 {band}: cached")
            continue
        r = s.get(
            "https://archive.stsci.edu/cgi-bin/dss_search",
            params={"v": survey, "r": f"{RA:.6f}", "d": f"{DEC:.6f}", "e": "J2000", "h": "4.0", "w": "4.0", "f": "fits", "c": "none"},
            timeout=60,
        )
        if r.ok and len(r.content) > 5000:
            fp.write_bytes(r.content)
            print(f"  DSS2 {band}: saved ({len(r.content)/1e3:.1f} KB)")
        else:
            print(f"  DSS2 {band}: failed HTTP {r.status_code} len={len(r.content)}")


if __name__ == "__main__":
    main()
