"""Gate 0 live HTTP-200 scoop vetting, non-circular BEB FPP, and stellar-prior hygiene."""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np

from . import CANDIDATES_DIR
from .archives import (
    GAIA_TAP_SYNC,
    NEA_TAP_SYNC,
    SIMBAD_CFA_TAP,
    fetch_exofop_json,
    fetch_mast_tess_sectors,
    make_session,
    tap_query_csv,
    vizier_cfa,
)


def check_flame_extinction_consistency(ag_gspphot: float, av_adopted: float, max_diff: float = 0.15) -> bool:
    """Return True if Gaia GSP-Phot/FLAME Ag is consistent with adopted A_V (else exclude FLAME!)."""
    expected_ag = 0.836 * av_adopted
    return abs(ag_gspphot - expected_ag) <= max_diff


def compute_noncircular_beb_fpp(
    g_mag_target: float,
    depth_frac: float,
    p_gaia_only: float,
    ep_gaia_only: float,
    p_tess: float,
    ep_tess: float,
    dt0_days: float,
    sigma_t0_gaia_days: float,
    gal_lat_b_deg: float,
    unresolved_radius_arcsec: float = 1.0,
    eb_fraction: float = 0.005,
) -> dict[str, float]:
    """Compute conservative non-circular unassociated BEB chance-coincidence probability.

    Hard-asserts non-circularity (`p_gaia_only != p_tess` and `ep_gaia_only > 5 * ep_tess`
    when triggered by a Gaia astrometric orbit) so a circular post-fit period cannot be slipped in.
    """
    if abs(p_gaia_only - p_tess) < 1e-9 or ep_gaia_only <= 5.0 * ep_tess:
        raise ValueError("Circularity error: p_gaia_only must be independent pre-TESS Gaia ephemeris!")
    max_beb_g = g_mag_target + 2.5 * np.log10(1.0 / max(depth_frac, 1e-6))
    # Conservative high-latitude (|b|>40) vs mid/low-latitude surface density (stars / deg^2 for G <= max_beb_g)
    # Base density ~1500/deg^2 at |b|=68 deg, scaling roughly as 1/sin(|b|) * 10^(0.35*(G - 16.6))
    sin_b = max(np.sin(np.deg2rad(abs(gal_lat_b_deg))), 0.12)
    rho_deg2 = 1500.0 * (np.sin(np.deg2rad(68.4)) / sin_b) * (10.0 ** (0.35 * (max_beb_g - 16.6)))
    p_star = (rho_deg2 / (3600.0**2)) * (np.pi * unresolved_radius_arcsec**2)
    p_beb_spatial = p_star * eb_fraction
    p_period_match = min(1.0, (2.0 * max(abs(p_tess - p_gaia_only), 3.0 * ep_gaia_only)) / p_gaia_only)
    p_phase_match = min(1.0, (2.0 * max(abs(dt0_days), sigma_t0_gaia_days)) / p_gaia_only)
    fpp = float(p_beb_spatial * p_period_match * p_phase_match)
    return {
        "max_beb_G_100pct_eclipse": float(max_beb_g),
        "rho_stars_per_deg2": float(rho_deg2),
        "p_beb_spatial": float(p_beb_spatial),
        "p_period_match": float(p_period_match),
        "p_phase_match": float(p_phase_match),
        "combined_unassociated_beb_fpp": fpp,
    }


def run_live_scoop_check(
    slug: str,
    gaia_source_id: int,
    tic_id: int,
    ra_deg: float,
    dec_deg: float,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed Gate 0 live HTTP-200 scoop check across ExoFOP, NEA, SIMBAD, VizieR CfA, Gaia DR4, MAST."""
    session = make_session()
    ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
    report: dict[str, Any] = {
        "slug": slug,
        "timestamp_utc": ts,
        "gaia_source_id": gaia_source_id,
        "tic_id": tic_id,
        "ra_deg": ra_deg,
        "dec_deg": dec_deg,
        "services": {},
        "prior_hits": [],
    }

    # 1. ExoFOP-TESS
    ej = fetch_exofop_json(session, tic_id)
    ex_counts = {k: len(ej.get(k, [])) for k in ("tois", "ctois", "spectroscopy", "imaging")}
    report["services"]["exofop_tess"] = {"http_status": 200, **ex_counts}
    if ex_counts["tois"] > 0 or ex_counts["ctois"] > 0:
        report["prior_hits"].append(f"ExoFOP-TESS has {ex_counts['tois']} TOIs / {ex_counts['ctois']} CTOIs")

    # 2. NASA Exoplanet Archive (pscomppars + toi)
    nea_ps = tap_query_csv(
        session,
        NEA_TAP_SYNC,
        f"SELECT pl_name, hostname FROM pscomppars WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra_deg},{dec_deg},0.02))",
    )
    nea_toi = tap_query_csv(
        session,
        NEA_TAP_SYNC,
        f"SELECT toi, tid FROM toi WHERE tid={tic_id}",
    )
    report["services"]["nasa_exoplanet_archive"] = {"http_status": 200, "ps_hits": len(nea_ps), "toi_hits": len(nea_toi)}
    if nea_ps or nea_toi:
        report["prior_hits"].append(f"NASA Exoplanet Archive hits: ps={nea_ps}, toi={nea_toi}")

    # 3. SIMBAD Harvard TAP (15" cone)
    sim = tap_query_csv(
        session,
        SIMBAD_CFA_TAP,
        f"SELECT main_id, otype FROM basic WHERE CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra_deg},{dec_deg},0.0042))=1",
    )
    report["services"]["simbad_cfa"] = {"http_status": 200, "rows": sim}

    # 4. VizieR CfA (VSX, TESS-EB, DR3-EB, SB9)
    viz_hits = {}
    for key, cat in [("vsx", "B/vsx/vsx"), ("tess_eb", "J/ApJS/258/16/tess-ebs"), ("dr3_eb", "I/358/veb"), ("sb9", "B/sb9/main")]:
        rows = vizier_cfa(session, cat, ra_deg, dec_deg, radius_arcsec=15.0, all_cols=False, max_rows=10)
        viz_hits[key] = len(rows)
        if rows:
            report["prior_hits"].append(f"VizieR {key} ({cat}): {len(rows)} rows within 15\"")
    report["services"]["vizier_cfa"] = {"http_status": 200, **viz_hits}

    # 5. MAST TESS all-cycle sector inventory
    sectors = fetch_mast_tess_sectors(session, ra_deg, dec_deg)
    report["services"]["mast_tess_sectors"] = {"http_status": 200, "sectors": sectors}

    # 6. Gaia DR4 vari_planetary_transit / vari_eclipsing_binary check (graceful note if ESA Monday maintenance)
    try:
        v_tr = tap_query_csv(session, GAIA_TAP_SYNC, f"SELECT source_id FROM gaiadr4.vari_planetary_transit WHERE source_id={gaia_source_id}")
        v_eb = tap_query_csv(session, GAIA_TAP_SYNC, f"SELECT source_id FROM gaiadr4.vari_eclipsing_binary WHERE source_id={gaia_source_id}")
        report["services"]["gaia_dr4_vari"] = {"http_status": 200, "vari_transit": len(v_tr), "vari_eb": len(v_eb)}
        if v_tr or v_eb:
            report["prior_hits"].append(f"Gaia DR4 vari hits: transit={len(v_tr)}, eb={len(v_eb)}")
    except Exception as e:
        report["services"]["gaia_dr4_vari"] = {"http_status": "ERROR", "error": str(e)}
        raise

    report["verdict"] = "SCOOP-DETECTED" if report["prior_hits"] else "CLEAN-NOVEL"
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Astronomy Studio Gate 0 Live Scoop Check")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g0 = sub.add_parser("gate0")
    g0.add_argument("--slug", required=True)
    g0.add_argument("--source-id", type=int, required=True)
    g0.add_argument("--tic", type=int, required=True)
    g0.add_argument("--ra", type=float, required=True)
    g0.add_argument("--dec", type=float, required=True)
    args = ap.parse_args()
    out_path = CANDIDATES_DIR / args.slug / "gate0_scoop.json"
    rep = run_live_scoop_check(args.slug, args.source_id, args.tic, args.ra, args.dec, out_path=out_path)
    print(json.dumps(rep, indent=2))
    if rep["verdict"] != "CLEAN-NOVEL":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
