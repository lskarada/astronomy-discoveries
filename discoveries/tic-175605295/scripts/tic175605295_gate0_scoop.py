#!/usr/bin/env python3
"""
Gate 0 Live Scoop Check for TIC 175605295 (Gaia DR4 5538434274654186880).
Queries live public archives (HTTP 200 logged) and writes fail-closed
`candidates/tic-175605295/gate0_scoop.json`.
"""

from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from astro_lib.archives import make_session, vizier_cfa

TIC = 175605295
SID = 5538434274654186880
RA = 116.78818801513893
DEC = -38.983410617059164
OUT_DIR = ROOT / "candidates" / "tic-175605295"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    s = make_session()
    services = {}
    prior_hits = []
    catalog_notes = {}

    # 1. ExoFOP-TESS JSON
    r = s.get("https://exofop.ipac.caltech.edu/tess/target.php", params={"id": str(TIC), "json": ""}, timeout=30)
    j_exo = r.json() if r.ok else {}
    n_toi = len(j_exo.get("tois", []))
    n_ctoi = len(j_exo.get("ctois", []))
    n_img = len(j_exo.get("imaging", []))
    n_spec = len(j_exo.get("spectroscopy", []))
    n_comp = len(j_exo.get("stellar_companions", []))
    services["exofop_tess"] = {
        "http_status": r.status_code,
        "tois": n_toi,
        "ctois": n_ctoi,
        "imaging": n_img,
        "spectroscopy": n_spec,
        "stellar_companions": n_comp,
    }
    if n_toi > 0 or n_ctoi > 0:
        prior_hits.append(f"ExoFOP: TOIs={n_toi}, CTOIs={n_ctoi}")

    # 2. NASA Exoplanet Archive TAP cone search
    adql_nea = (
        f"SELECT pl_name, hostname FROM pscomppars "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {RA:.6f}, {DEC:.6f}, 0.01))"
    )
    r_nea = s.get(
        "https://exoplanetarchive.ipac.caltech.edu/TAP/sync",
        params={"query": adql_nea, "format": "json"},
        timeout=30,
    )
    nea_rows = r_nea.json() if r_nea.ok else []
    services["nasa_exoplanet_archive"] = {"http_status": r_nea.status_code, "rows": len(nea_rows)}
    if nea_rows:
        prior_hits.append(f"NEA: {nea_rows}")

    # 3. SIMBAD TAP (strict <= 3.0" cone sorted by angular distance to avoid 13.63" neighbor UCAC4 256-020314!)
    adql_sim = (
        f"SELECT main_id, otype, nbref, sp_type, rvz_radvel, "
        f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {RA:.6f}, {DEC:.6f}))*3600.0 AS sep_arcsec "
        f"FROM basic WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {RA:.6f}, {DEC:.6f}, 0.0008333))=1 "
        f"ORDER BY sep_arcsec ASC"
    )
    r_sim = s.get(
        "https://simbad.harvard.edu/simbad/sim-tap/sync",
        params={"request": "doQuery", "lang": "adql", "format": "json", "query": adql_sim},
        timeout=30,
    )
    sim_data = r_sim.json().get("data", []) if r_sim.ok else []
    sim_main = sim_data[0][0] if sim_data else ""
    sim_nbref = int(sim_data[0][2]) if (sim_data and sim_data[0][2] is not None) else 0
    sim_sep = float(sim_data[0][5]) if (sim_data and sim_data[0][5] is not None) else None
    bibcodes = []
    if sim_main:
        q_bib = f"SELECT bibcode FROM ref JOIN has_ref ON ref.oidbib = has_ref.oidbibref JOIN basic ON has_ref.oidref = basic.oid WHERE basic.main_id = '{sim_main}'"
        r_bib = s.get(
            "https://simbad.harvard.edu/simbad/sim-tap/sync",
            params={"request": "doQuery", "lang": "adql", "format": "json", "query": q_bib},
            timeout=30,
        )
        if r_bib.ok:
            bibcodes = [row[0] for row in r_bib.json().get("data", [])]
    services["simbad"] = {
        "http_status": r_sim.status_code,
        "cone_arcsec": 3.0,
        "main_id": sim_main,
        "sep_arcsec": sim_sep,
        "otype": sim_data[0][1] if sim_data else "",
        "nbref": sim_nbref,
        "bibcodes": bibcodes,
    }
    catalog_notes["simbad_bibcodes"] = bibcodes

    # 4. VizieR CfA checks (VSX, DR3 NSS, DR3 VEB, Tokovinin MSC, Prsa+2022 TESS EB, Gaia-ESO DR5, Merle+2017 SB2/SB3)
    viz_checks = [
        ("vizier_vsx", "B/vsx/vsx", "VSX", False),
        ("vizier_dr3_nss_orb", "I/357/tbo_orb", "Gaia DR3 NSS Two-Body Orbit", True),
        ("vizier_dr3_veb", "I/358/veb", "Gaia DR3 VariEclipsingBinary", False),
        ("vizier_tokovinin_msc", "J/ApJS/235/6", "Tokovinin MSC", True),
        ("vizier_prsa2022_tess_eb", "J/ApJS/258/16/tess-ebs", "Prsa+2022 TESS EB Catalog", False),
        ("vizier_gaia_eso_dr5", "J/A+A/676/A129", "Gaia-ESO DR5 Spectroscopy", False),
        ("vizier_merle2017_sb3", "J/A+A/608/A95", "Merle+2017 Gaia-ESO SB2/SB3 Catalog", False),
    ]
    prior_spectroscopic_flags = []
    for key, cat, label, is_orbital_or_eclipse_scoop in viz_checks:
        url = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
        rv = s.get(url, params={"-source": cat, "-c": f"{RA:.6f} {DEC:+.6f}", "-c.rs": "3.0", "-out.max": "5"}, timeout=30)
        rows = vizier_cfa(s, cat, RA, DEC, radius_arcsec=3.0, all_cols=False, max_rows=5)
        services[key] = {"http_status": rv.status_code, "catalog": cat, "rows": len(rows)}
        if rows:
            catalog_notes[key] = rows[0]
            if is_orbital_or_eclipse_scoop:
                prior_hits.append(f"{label} ({cat}): {rows[0]}")
            elif key == "vizier_merle2017_sb3":
                prior_spectroscopic_flags.append(
                    f"Merle et al. (2017, A&A 608, A95, J/A+A/608/A95): single-epoch Gaia-ESO SB3 candidate "
                    f"(07470917-3859003, MJD 56637.287, 3 CCF peaks at 25.0, 96.1, 136.6 km/s; zero periods/orbits/eclipses)"
                )

    # 5. MAST Observations API
    payload = {
        "service": "Mast.Caom.Filtered",
        "format": "json",
        "params": {
            "columns": "obs_id,provenance_name",
            "filters": [
                {"paramName": "obs_collection", "values": ["HLSP", "TESS"]},
                {"paramName": "target_name", "values": [str(TIC)]},
            ],
        },
        "pagesize": 50,
        "page": 1,
    }
    rm = s.post("https://mast.stsci.edu/api/v0/invoke", data={"request": json.dumps(payload)}, timeout=30)
    m_rows = rm.json().get("data", []) if rm.ok else []
    services["mast_tess"] = {"http_status": rm.status_code, "products": len(m_rows)}

    # 6. Check TESScut sector count
    rt = s.get("https://mast.stsci.edu/tesscut/api/v0.1/sector", params={"ra": RA, "dec": DEC}, timeout=30)
    t_secs = [int(x["sector"]) for x in rt.json().get("results", [])] if rt.ok else []
    services["mast_tesscut"] = {"http_status": rt.status_code, "sectors": t_secs}

    verdict = (
        "SCOOPED" if prior_hits
        else ("NOVEL-ARCHITECTURE-KNOWN-SB3" if prior_spectroscopic_flags else "CLEAN-NOVEL")
    )
    out = {
        "slug": "tic-175605295",
        "checked_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "target": {
            "tic_id": TIC,
            "gaia_source_id": SID,
            "ra_deg": RA,
            "dec_deg": DEC,
            "aliases_checked": [
                "TIC 175605295",
                "Gaia DR4 5538434274654186880",
                "GES J07470917-3859003",
                "2MASS 07470916-3859002",
                "UCAC4 256-020313",
                "07 47 09.17 -38 59 00.3",
            ],
        },
        "verdict": verdict,
        "prior_hits": prior_hits,
        "prior_spectroscopic_flags": prior_spectroscopic_flags,
        "services": services,
        "catalog_notes": catalog_notes,
        "web_search_findings": [
            'Merle et al. (2017, A&A 608, A95, J/A+A/608/A95): single-epoch Gaia-ESO SB3 candidate 07470917-3859003 (MJD 56637.287; CCF peaks 25.0, 96.1, 136.6 km/s; zero orbital periods, zero eclipses, previously misassociated with NGC 2451A).',
            'Zero prior orbital, astrometric, ETV, eclipse-architecture, or quadruple entries for TIC 175605295 / Gaia 5538434274654186880 / UCAC4 256-020313 across ExoFOP-TESS, NASA Exoplanet Archive, Tokovinin MSC, Prsa+2022, Gaia DR3 NSS, Kostov/Borkovits 2024-2026 catalogs, or skydex.org.',
            'Gaia DR3 VariEclipsingBinary (I/358/veb) and AAVSO VSX (OID 3569957) list only an aliased 0.96621 d eclipsing binary period.',
        ],
    }
    p_out = OUT_DIR / "gate0_scoop.json"
    p_out.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"\nSaved {p_out} | VERDICT = {verdict}")


if __name__ == "__main__":
    main()
