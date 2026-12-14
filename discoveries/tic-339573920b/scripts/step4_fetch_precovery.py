#!/usr/bin/env python3
"""
Step 4 (v2): Clean requests+certifi Multi-Telescope Archival Precovery Fetcher
for TIC 339573920 (Gaia-BDASOI-00386) & TYC 903-367-1 (TIC 339573918).
"""

import json
import certifi
import requests
from pathlib import Path

OUT_DIR = Path("/Users/lskarada/Lance/Research/Personal/astronomy/data/bdasoi386_precovery")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TGT_RA, TGT_DEC = 209.0951875, 11.7934759
COMP_RA, COMP_DEC = 209.084930, 11.801169

S = requests.Session()
S.headers.update({"User-Agent": "Mozilla/5.0 (AstronomyArchivalCheck/1.0)"})
S.verify = certifi.where()


def get_save(url, out_path=None, params=None, timeout=35):
    r = S.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    if out_path is not None:
        Path(out_path).write_bytes(r.content)
    return r


def main():
    summary = {}

    # 1. Palomar ZTF Archival Light Curves (IRSA API: zg, zr, zi; 2018-2026)
    print("=== 1. Palomar ZTF Archival Light Curves ===")
    for label, ra, dec in [("tgt", TGT_RA, TGT_DEC), ("comp", COMP_RA, COMP_DEC)]:
        try:
            url = (
                f"https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves"
                f"?POS=CIRCLE+{ra}+{dec}+0.0014&FORMAT=CSV"
            )
            r = get_save(url, OUT_DIR / f"ztf_{label}.csv", timeout=60)
            lines = r.text.splitlines()
            print(f"  ZTF {label}: HTTP {r.status_code}, {max(0, len(lines)-1)} rows, {len(r.content)} bytes")
            summary[f"ztf_{label}_rows"] = max(0, len(lines) - 1)
        except Exception as e:
            print(f"  ZTF {label} failed:", e)
            summary[f"ztf_{label}_error"] = str(e)

    # 2. 1950s POSS1 Red/Blue + 1990s DSS2 Red FITS cutouts (STScI DSS)
    print("\n=== 2. 1950s POSS1 & 1990s DSS2 Archival Plates ===")
    for survey in ["poss1_red", "poss1_blue", "poss2ukstu_red"]:
        try:
            url = "https://archive.stsci.edu/cgi-bin/dss_search"
            params = {
                "v": survey, "r": f"{TGT_RA}", "d": f"{TGT_DEC}",
                "e": "J2000", "h": "2.0", "w": "2.0", "f": "fits",
                "c": "none", "fov": "NONE", "v3": "",
            }
            r = get_save(url, OUT_DIR / f"{survey}.fits", params=params, timeout=45)
            is_fits = r.content[:6] == b"SIMPLE"
            print(f"  {survey}: HTTP {r.status_code}, {len(r.content)} bytes, valid_FITS={is_fits}")
            summary[f"dss_{survey}"] = {"bytes": len(r.content), "valid_fits": is_fits}
        except Exception as e:
            print(f"  {survey} failed:", e)
            summary[f"dss_{survey}_error"] = str(e)

    # 3. Pan-STARRS1 DR2 multi-epoch detections & g/i FITS cutouts
    print("\n=== 3. Pan-STARRS1 DR2 Multi-Epoch Detections & FITS ===")
    try:
        r = get_save(
            "https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/detection.csv",
            OUT_DIR / "ps1_dr2_detections.csv",
            params={"ra": TGT_RA, "dec": TGT_DEC, "radius": 0.0014, "pagesize": 500},
            timeout=45,
        )
        lines = r.text.splitlines()
        print(f"  PS1 DR2 detections: HTTP {r.status_code}, {max(0, len(lines)-1)} rows")
        summary["ps1_detections_rows"] = max(0, len(lines) - 1)
    except Exception as e:
        print("  PS1 DR2 detections failed:", e)
        summary["ps1_detections_error"] = str(e)

    try:
        r = get_save(
            "https://ps1images.stsci.edu/cgi-bin/ps1filenames.py",
            OUT_DIR / "ps1_filenames.txt",
            params={"ra": TGT_RA, "dec": TGT_DEC, "filters": "gi"},
            timeout=30,
        )
        for ln in r.text.strip().splitlines()[1:]:
            parts = ln.split()
            if len(parts) >= 8:
                filt, fname = parts[4], parts[7]
                r2 = get_save(
                    "https://ps1images.stsci.edu/cgi-bin/fitscut.cgi",
                    OUT_DIR / f"ps1_{filt}.fits",
                    params={"ra": TGT_RA, "dec": TGT_DEC, "size": 240, "format": "fits", "red": fname},
                    timeout=45,
                )
                print(f"  PS1 {filt} FITS: HTTP {r2.status_code}, {len(r2.content)} bytes, valid_FITS={r2.content[:6]==b'SIMPLE'}")
                summary[f"ps1_{filt}_fits"] = {"bytes": len(r2.content), "valid_fits": r2.content[:6] == b"SIMPLE"}
    except Exception as e:
        print("  PS1 FITS cutout failed:", e)
        summary["ps1_fits_error"] = str(e)

    # 4. Legacy Survey DR10 Tractor & DESI/SDSS spectra via Legacy Survey Viewer API
    print("\n=== 4. Legacy Survey Viewer API (LS DR10 Tractor + DESI + SDSS Spectra) ===")
    ddeg = 0.0167
    for layer in ["ls-dr10", "spec-desi-dr1", "spec-sdss"]:
        try:
            url = (
                f"https://www.legacysurvey.org/viewer/cat.json?"
                f"ralo={TGT_RA-ddeg}&rahi={TGT_RA+ddeg}&declo={TGT_DEC-ddeg}&dechi={TGT_DEC+ddeg}&layer={layer}"
            )
            r = get_save(url, OUT_DIR / f"lsviewer_{layer}.json", timeout=30)
            js = r.json()
            n_obj = len(js.get("rd", []))
            print(f"  LS Viewer {layer}: HTTP {r.status_code}, N={n_obj}, keys={list(js.keys())[:8]}")
            summary[f"lsviewer_{layer}"] = n_obj
        except Exception as e:
            print(f"  LS Viewer {layer}: {e}")
            summary[f"lsviewer_{layer}_error"] = str(e)

    # 5. VizieR CfA Mirror (fast!) for LAMOST, APOGEE, SDSS, CRTS, SuperWASP
    print("\n=== 5. VizieR CfA Mirror (LAMOST, APOGEE, SDSS, SuperWASP, CRTS) ===")
    vizier_cats = [
        ("lamost_dr7_lrs", "V/156/dr7lrs"),
        ("lamost_dr7_mrs", "V/156/dr7mrs"),
        ("lamost_dr8_lrs", "V/159/dr8lrs"),
        ("lamost_dr9_lrs", "V/164/dr5"),
        ("apogee_dr17", "III/286/catalog"),
        ("sdss_dr16", "V/154/sdss16"),
        ("superwasp_var", "J/A+A/517/A73"),
        ("crts_per", "J/ApJS/213/9"),
        ("asassn_var", "II/366/catv2021"),
    ]
    for tag, cat in vizier_cats:
        try:
            r = get_save(
                "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv",
                OUT_DIR / f"vizier_{tag}.tsv",
                params={"-source": cat, "-c": f"{TGT_RA} {TGT_DEC}", "-c.rs": "60", "-out.max": "50"},
                timeout=20,
            )
            data_lines = [
                ln for ln in r.text.splitlines()
                if ln.strip() and not ln.startswith("#") and not ln.startswith("-")
            ]
            # First 2 non-comment lines are header & units when rows exist
            nrows = max(0, len(data_lines) - 2) if len(data_lines) >= 3 else 0
            print(f"  VizieR {tag} ({cat}): {nrows} rows")
            if nrows > 0:
                print("    hdr:", data_lines[0][:120])
                for dl in data_lines[2:5]:
                    print("    row:", dl[:140])
            summary[f"vizier_{tag}"] = nrows
        except Exception as e:
            print(f"  VizieR {tag}: {e}")
            summary[f"vizier_{tag}_error"] = str(e)

    # 6. ExoFOP-TESS JSON for TIC 339573918 (wide companion)
    print("\n=== 6. ExoFOP-TESS TIC 339573918 Check ===")
    try:
        r = get_save(
            "https://exofop.ipac.caltech.edu/tess/target.php",
            OUT_DIR / "exofop_339573918.json",
            params={"id": "339573918", "json": ""},
            timeout=25,
        )
        ej = r.json()
        counts = {k: len(ej.get(k, [])) for k in ["imaging", "spectroscopy", "tois", "ctois"]}
        print("  ExoFOP TIC 339573918:", counts)
        summary["exofop_339573918"] = counts
    except Exception as e:
        print("  ExoFOP 339573918 failed:", e)

    (OUT_DIR / "fetch_summary_v2.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved fetch summary to", OUT_DIR / "fetch_summary_v2.json")


if __name__ == "__main__":
    main()
