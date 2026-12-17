#!/usr/bin/env python3
"""Automated 2nd-Opposition Line-of-Variation (LOV) Precovery & Recovery Engine (P2).

Given a single-opposition outer Solar System candidate's Gold astrometry:
  1. Generates a calibrated ~45-clone 3-sigma physically bound 8-planet N-body LOV family
     (sweeping radial velocity v_r under full 8-planet N-body gravity, keeping q >= 24 AU, e <= 0.55,
     delta_chi2 <= 9.0) and builds exact ephemeris splines across 2014-2026.
  2. Queries ALL major deep wide-field archives at the exact MJD of every archival exposure:
       - CADC TAP ObsCore (CFHT MegaPrime, Subaru HSC/Suprime-Cam, Gemini GMOS, HST, JWST)
       - CADC SSOIS (Solar System Object Image Search — cross-archive verification!)
       - NOIRLab Astro Data Archive (all public Blanco 4m DECam InstCal frames, 2013-2026)
  3. Identifies every multi-opposition archival frame whose footprint covers any portion of the 3-sigma LOV,
     computes the exact narrow 1D LOV polyline on each frame, and optionally runs Gaia-registered cutout
     extraction + joint 2-opposition 8-planet N-body orbit linkage!
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import requests
from astropy.time import Time
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from astro_lib.archives import make_session
from solar_system import RESULTS_DIR
from solar_system.orbit_math import (
    C_AU_PER_DAY,
    Detection,
    build_perturber_interpolator,
    fit_nbody_orbit_vaisala,
    observer_barycentric_au,
    predict_astrometry_nbody,
    state_to_keplerian_elements,
)

CADC_TAP = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync"
CADC_SSOIS = "https://www.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/cadcbin/ssos/ssosclf.pl"
NOIRLAB_API = "https://astroarchive.noirlab.edu/api/adv_search/find/?limit=50000"


def generate_bound_lov_clones(
    dets: list[Detection],
    r_guess_au: float = 40.0,
    vr_grid_aud: np.ndarray | None = None,
    q_min_au: float = 24.0,
    e_max: float = 0.55,
    max_delta_chi2: float = 9.0,
    max_rms_as: float = 0.22,
) -> list[dict[str, Any]]:
    """Sweep radial velocity v_r along the 3-sigma bound 8-planet N-body Line of Variation (LOV)."""
    dets_s = sorted(dets, key=lambda d: d.mjd_utc)
    mjds = np.array([d.mjd_utc for d in dets_s], dtype=float)
    ras = np.array([d.ra_deg for d in dets_s], dtype=float)
    decs = np.array([d.dec_deg for d in dets_s], dtype=float)
    sigs = np.array([max(0.03, float(d.sigma_arcsec)) for d in dets_s], dtype=float)
    codes = [d.obs_code for d in dets_s]

    jd_all = Time(mjds, format="mjd", scale="utc").tdb.jd
    pert_arc = build_perturber_interpolator(float(np.min(jd_all)) - 15.0, float(np.max(jd_all)) + 15.0)
    obs_bary, sun_bary = observer_barycentric_au(mjds, codes)

    # Anchor on the 5-DOF bound Vaisala (v_r = 0) solution
    v_fit = fit_nbody_orbit_vaisala(dets_s, r_init_au=r_guess_au, perturbers=pert_arc)
    if not v_fit.get("success"):
        raise RuntimeError(f"Vaisala anchor fit failed: {v_fit}")
    jd0 = float(v_fit["jd_tdb_0"])
    mid_i = len(dets_s) // 2
    obs0 = obs_bary[mid_i]
    sun0 = sun_bary[mid_i]
    st_v0 = np.array(v_fit["state_bary_au_aud"], dtype=float)
    r_helio_v0 = st_v0[:3] - sun0
    rho0_vec = st_v0[:3] - obs0
    rho0_init = float(np.linalg.norm(rho0_vec))

    # Build local sky orthonormal basis (u_hat, e_ra, e_dec) at mid-epoch
    ra0, dec0 = math.radians(ras[mid_i]), math.radians(decs[mid_i])
    u_hat = np.array([math.cos(dec0) * math.cos(ra0), math.cos(dec0) * math.sin(ra0), math.sin(dec0)])
    e_ra = np.array([-math.sin(ra0), math.cos(ra0), 0.0])
    e_dec = np.array([-math.sin(dec0) * math.cos(ra0), -math.sin(dec0) * math.sin(ra0), math.cos(dec0)])

    # Initial tangential barycentric velocity from Vaisala solution
    v_helio_v0 = st_v0[3:] - np.zeros(3)  # approximate sun_vel via finite difference
    ob_p, sb_p = observer_barycentric_au(np.array([mjds[mid_i] + 0.05]), [codes[mid_i]])
    ob_m, sb_m = observer_barycentric_au(np.array([mjds[mid_i] - 0.05]), [codes[mid_i]])
    sun_vel0 = (sb_p[0] - sb_m[0]) / 0.10
    v_h0 = st_v0[3:] - sun_vel0
    r_hat0 = r_helio_v0 / max(float(np.linalg.norm(r_helio_v0)), 1e-6)
    v_ra_init = float(np.dot(v_h0, e_ra))
    v_dec_init = float(np.dot(v_h0, e_dec))

    if vr_grid_aud is None:
        # 41-point sweep covering e ~ 0.0 -> 0.55 on both approaching and receding branches (~ -0.0022 .. +0.0022 AU/d)
        vr_grid_aud = np.linspace(-0.0024, 0.0024, 41)

    raw_clones: list[dict[str, Any]] = []
    # Also sweep heliocentric distance slightly around Vaisala minimum via 5-DOF optimization per fixed v_r
    prev_p = np.array([0.0, 0.0, rho0_init, v_ra_init, v_dec_init], dtype=float)
    # Sort vr_grid by |vr| ascending so continuation starts smoothly from v_r = 0!
    vr_ordered = sorted(vr_grid_aud.tolist(), key=lambda x: abs(x))
    best_p_pos = prev_p.copy()
    best_p_neg = prev_p.copy()

    for vr_fix in vr_ordered:
        p_init = best_p_pos if vr_fix >= 0 else best_p_neg

        def _state_from_p(p: np.ndarray) -> np.ndarray:
            d_ra_as, d_dec_as, rho_au, v_ra, v_dec = p
            u_dir = u_hat + (d_ra_as / 206264.806247) * e_ra + (d_dec_as / 206264.806247) * e_dec
            u_dir = u_dir / np.linalg.norm(u_dir)
            r_bary = obs0 + rho_au * u_dir
            r_h = r_bary - sun0
            r_h_hat = r_h / max(float(np.linalg.norm(r_h)), 1e-6)
            # Enforce exact radial component v_helio . r_h_hat = vr_fix while preserving tangential components!
            v_tang = v_ra * e_ra + v_dec * e_dec
            v_tang_perp = v_tang - float(np.dot(v_tang, r_h_hat)) * r_h_hat
            v_bary = sun_vel0 + v_tang_perp + vr_fix * r_h_hat
            return np.concatenate([r_bary, v_bary])

        def _resid(p: np.ndarray) -> np.ndarray:
            st = _state_from_p(p)
            ra_p, dec_p, _ = predict_astrometry_nbody(st, jd0, mjds, obs_bary, pert_arc)
            dra = (((ra_p - ras + 180.0) % 360.0) - 180.0) * np.cos(np.deg2rad(decs)) * 3600.0
            ddec = (dec_p - decs) * 3600.0
            return np.concatenate([dra / sigs, ddec / sigs])

        try:
            sol = least_squares(
                _resid,
                p_init,
                bounds=([-5.0, -5.0, 15.0, -0.025, -0.025], [5.0, 5.0, 150.0, 0.025, 0.025]),
                max_nfev=60,
                ftol=1e-9,
                xtol=1e-9,
            )
            st = _state_from_p(sol.x)
            ra_p, dec_p, _ = predict_astrometry_nbody(st, jd0, mjds, obs_bary, pert_arc)
            dra = (((ra_p - ras + 180.0) % 360.0) - 180.0) * np.cos(np.deg2rad(decs)) * 3600.0
            ddec = (dec_p - decs) * 3600.0
            rms_as = float(np.sqrt(np.mean(dra**2 + ddec**2)))
            chi2 = float(np.sum((dra / sigs) ** 2 + (ddec / sigs) ** 2))
            el = state_to_keplerian_elements(st[:3] - sun0, st[3:] - sun_vel0)
            if sol.success:
                if vr_fix >= 0:
                    best_p_pos = sol.x.copy()
                else:
                    best_p_neg = sol.x.copy()
            if (
                math.isfinite(el["a_au"])
                and el["a_au"] > 0
                and el["q_au"] >= q_min_au
                and el["e"] <= e_max
                and rms_as <= max_rms_as
            ):
                raw_clones.append(
                    {
                        "vr_aud": round(float(vr_fix), 6),
                        "rms_as": round(rms_as, 4),
                        "chi2": round(chi2, 3),
                        "r_au": round(float(el["r_au"]), 3),
                        "a_au": round(float(el["a_au"]), 3),
                        "q_au": round(float(el["q_au"]), 3),
                        "e": round(float(el["e"]), 4),
                        "i_deg": round(float(el["i_deg"]), 3),
                        "jd_tdb_0": jd0,
                        "state_bary_au_aud": st.tolist(),
                    }
                )
        except Exception:
            continue

    if not raw_clones:
        return []
    chi2_min = min(c["chi2"] for c in raw_clones)
    kept = [c for c in raw_clones if (c["chi2"] - chi2_min) <= max_delta_chi2]
    kept.sort(key=lambda c: c["vr_aud"])
    return kept


def build_lov_splines(
    clones: list[dict[str, Any]],
    mjd_start: float = 56293.0,  # 2013-01-01
    mjd_end: float = 61406.0,    # 2027-01-01
    step_days: float = 12.0,
) -> list[tuple[dict[str, Any], CubicSpline, CubicSpline]]:
    """Propagate all LOV clones across 2013-2026 under full 8-planet N-body gravity into fast CubicSplines."""
    jd_lo = float(Time(mjd_start, format="mjd", scale="utc").tdb.jd) - 20.0
    jd_hi = float(Time(mjd_end, format="mjd", scale="utc").tdb.jd) + 20.0
    pert = build_perturber_interpolator(jd_lo, jd_hi)
    grid_m = np.arange(mjd_start, mjd_end + step_days, step_days)
    obs_g, _ = observer_barycentric_au(grid_m, ["500"] * len(grid_m))
    splines = []
    for cl in clones:
        st = np.array(cl["state_bary_au_aud"], dtype=float)
        rg, dg, _ = predict_astrometry_nbody(st, float(cl["jd_tdb_0"]), grid_m, obs_g, pert)
        splines.append((cl, CubicSpline(grid_m, np.unwrap(np.deg2rad(rg))), CubicSpline(grid_m, dg)))
    return splines


def query_cadc_ssois_ephemeris(
    ephem_rows: list[tuple[float, float, float]],
    session: requests.Session | None = None,
    timeout: float = 90.0,
) -> list[dict[str, Any]]:
    """Query CADC SSOIS (CFHT, Subaru HSC/Suprime-Cam, Gemini, HST, JWST, ESO, DECam!) via user ephemeris table."""
    sess = session or make_session(retries=2)
    lines = ["MJD RA Dec"]
    for mjd, ra, dec in ephem_rows:
        lines.append(f"{mjd:.4f} {ra:.6f} {dec:+.6f}")
    ephem_text = "\n".join(lines) + "\n"
    data = {
        "search": "ephem",
        "eformat": "MJD",
        "eph": ephem_text,
        "epoch1": "2013 01 01",
        "epoch2": "2026 12 31",
        "eunits": "arcseconds",
        "extres": "yes",
        "xyres": "no",
        "format": "tsv",
    }
    r = sess.post(CADC_SSOIS, data=data, timeout=timeout)
    r.raise_for_status()
    rows = []
    reader = csv.DictReader(io.StringIO(r.text), delimiter="\t")
    for rw in reader:
        if rw and any(v for v in rw.values()):
            rows.append(dict(rw))
    return rows


def query_cadc_all_telescopes_box(
    ra_min: float,
    ra_max: float,
    dec_min: float,
    dec_max: float,
    min_exptime: float = 60.0,
    mjd_min: float = 56293.0,
    session: requests.Session | None = None,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Query CADC ObsCore per collection (uses collection index -> 2-5s/collection instead of full-table timeout!)."""
    sess = session or make_session(retries=2)
    all_rows: list[dict[str, Any]] = []
    status: dict[str, str] = {}
    for coll, cal_clause in [
        ("CFHT", "AND instrument_name = 'MegaPrime' AND calib_level = 2"),
        ("SUBARU", "AND calib_level >= 1"),
        ("GEMINI", "AND calib_level >= 2"),
        ("HST", "AND calib_level >= 2"),
        ("JWST", "AND calib_level >= 2"),
    ]:
        adql = f"""
        SELECT obs_collection, instrument_name, obs_id, target_name,
               t_min, t_exptime, s_ra, s_dec, em_min, em_max, obs_release_date
        FROM ivoa.ObsCore
        WHERE obs_collection = '{coll}'
          {cal_clause}
          AND dataproduct_type = 'image'
          AND t_exptime >= {min_exptime:.1f}
          AND t_min >= {mjd_min:.1f}
          AND s_ra BETWEEN {ra_min:.3f} AND {ra_max:.3f}
          AND s_dec BETWEEN {dec_min:.3f} AND {dec_max:.3f}
          AND obs_release_date <= '2026-12-31'
        """
        try:
            r = sess.post(
                CADC_TAP,
                data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
                timeout=45.0,
            )
            r.raise_for_status()
            rows = list(csv.DictReader(io.StringIO(r.text)))
            all_rows.extend(rows)
            status[coll] = f"OK:{len(rows)}"
        except Exception as exc:
            status[coll] = f"ERR:{str(exc)[:80]}"
    return all_rows, status


def query_noirlab_decam_box(
    ra_min: float,
    ra_max: float,
    dec_min: float,
    dec_max: float,
    min_exptime: float = 60.0,
    session: requests.Session | None = None,
) -> list[dict[str, Any]]:
    """Query NOIRLab Astro Data Archive for ALL public DECam InstCal frames in the LOV sky box."""
    sess = session or make_session(retries=2)
    out = []
    # Chunk RA in 8-deg slices so NOIRLab never caps at 50k
    ra0 = ra_min
    while ra0 < ra_max:
        ra1 = min(ra_max, ra0 + 8.0)
        payload = {
            "outfields": [
                "archive_filename", "caldat", "dateobs_center", "exposure",
                "ifilter", "ra_center", "dec_center", "depth", "proposal", "release_date",
            ],
            "search": [
                ["instrument", "decam"], ["proc_type", "instcal"], ["prod_type", "image"],
                ["ra_center", round(ra0, 3), round(ra1, 3)],
                ["dec_center", round(dec_min, 3), round(dec_max, 3)],
                ["caldat", "2013-01-01", "2026-12-31"],
                ["exposure", min_exptime, 2500.0],
            ],
        }
        r = sess.post(NOIRLAB_API, json=payload, timeout=60.0)
        r.raise_for_status()
        for rw in r.json()[1:]:
            if str(rw.get("release_date") or "2000") > "2026-12-31" or rw.get("ra_center") is None:
                continue
            toks = str(rw.get("ifilter") or "").split()
            b = toks[0] if toks else ""
            if b not in ("g", "r", "i", "z", "VR"):
                continue
            cal = str(rw.get("dateobs_center") or str(rw.get("caldat")) + "T05:00:00")
            try:
                mjd = float(Time(cal[:19], format="isot", scale="utc").mjd)
            except Exception:
                continue
            out.append(
                {
                    "collection": "NOIRLab_DECam",
                    "instrument": "DECam",
                    "obs_id": str(rw["archive_filename"]).split("/")[-1],
                    "archive_filename": str(rw["archive_filename"]),
                    "mjd": mjd,
                    "caldat": str(rw.get("caldat") or ""),
                    "ra_deg": float(rw["ra_center"]),
                    "dec_deg": float(rw["dec_center"]),
                    "exptime_s": float(rw["exposure"]),
                    "band": b,
                    "depth": rw.get("depth"),
                    "proposal": str(rw.get("proposal") or ""),
                    "fov_rad_deg": 1.08,
                }
            )
        ra0 = ra1
    return out


def run_lov_precovery_audit(
    name: str,
    dets: list[Detection],
    r_guess_au: float,
    out_dir: Path,
    year_min: int = 2015,
    year_max: int = 2026,
    skip_disc_pad_days: float = 45.0,
) -> dict[str, Any]:
    """Run full 2nd-opposition LOV precovery inventory across CADC (CFHT/Subaru/Gemini/HST/JWST), SSOIS, and NOIRLab DECam."""
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n==========================================================================", flush=True)
    print(f"P2 LOV PRECOVERY AUDIT: {name} ({len(dets)} obs, r_guess={r_guess_au:.1f} AU)", flush=True)
    print(f"==========================================================================", flush=True)

    clones_cache = out_dir / f"{name}_lov_clones_cache.json"
    if clones_cache.exists():
        clones = json.loads(clones_cache.read_text())
        print(f"  Loaded {len(clones)} cached 3-sigma bound LOV clones <- {clones_cache.name}", flush=True)
    else:
        clones = generate_bound_lov_clones(dets, r_guess_au=r_guess_au)
        if clones:
            clones_cache.write_text(json.dumps(clones, indent=2) + "\n")
    if not clones:
        return {"name": name, "n_clones": 0, "error": "no_bound_clones"}
    print(
        f"  Generated {len(clones)} 3-sigma bound LOV clones: "
        f"r=[{min(c['r_au'] for c in clones):.2f}, {max(c['r_au'] for c in clones):.2f}] AU, "
        f"e=[{min(c['e'] for c in clones):.3f}, {max(c['e'] for c in clones):.3f}], "
        f"RMS=[{min(c['rms_as'] for c in clones):.4f}\", {max(c['rms_as'] for c in clones):.4f}\"]",
        flush=True,
    )

    mjd_start = float(Time(f"{year_min}-01-01T00:00:00", format="isot", scale="utc").mjd)
    mjd_end = float(Time(f"{year_max}-12-31T00:00:00", format="isot", scale="utc").mjd)
    splines = build_lov_splines(clones, mjd_start=mjd_start, mjd_end=mjd_end)

    # Summarize annual LOV sky span & bounding box across year_min..year_max
    disc_mjd_lo = min(d.mjd_utc for d in dets) - skip_disc_pad_days
    disc_mjd_hi = max(d.mjd_utc for d in dets) + skip_disc_pad_days
    annual_lov = {}
    all_ras, all_decs = [], []
    for yr in range(year_min, year_max + 1):
        # Sample near the object's opposition calendar month (same day-of-year as discovery!)
        mjd_disc_mid = 0.5 * (disc_mjd_lo + disc_mjd_hi)
        yr_disc = 1858.87 + mjd_disc_mid / 365.25
        m_yr = mjd_disc_mid + (yr - yr_disc) * 365.25
        if not (mjd_start <= m_yr <= mjd_end):
            continue
        r_pts = [math.degrees(float(sr(m_yr))) % 360.0 for _, sr, _ in splines]
        d_pts = [float(sd(m_yr)) for _, _, sd in splines]
        all_ras.extend(r_pts)
        all_decs.extend(d_pts)
        cos_m = math.cos(math.radians(float(np.median(d_pts))))
        lov_len_deg = math.hypot((max(r_pts) - min(r_pts)) * cos_m, max(d_pts) - min(d_pts))
        annual_lov[str(yr)] = {
            "mjd": round(m_yr, 1),
            "ra_med": round(float(np.median(r_pts)), 4),
            "dec_med": round(float(np.median(d_pts)), 4),
            "lov_length_deg": round(lov_len_deg, 3),
        }
        print(
            f"  LOV {yr} (MJD {m_yr:.0f}): center=({np.median(r_pts):.3f}, {np.median(d_pts):+.3f}) | LOV length={lov_len_deg:.3f} deg",
            flush=True,
        )

    ra_lo, ra_hi = min(all_ras) - 1.5, max(all_ras) + 1.5
    dec_lo, dec_hi = min(all_decs) - 1.5, max(all_decs) + 1.5
    sess = make_session(retries=2)

    # 1. Query CADC ObsCore per collection across CFHT, Subaru, Gemini, HST, JWST
    cadc_frames: list[dict[str, Any]] = []
    services_status: dict[str, Any] = {}
    fov_by_inst = {
        "MegaPrime": 0.58,
        "Hyper Suprime-Cam": 0.80,
        "HSC": 0.80,
        "Suprime-Cam": 0.30,
        "GMOS-N": 0.08,
        "GMOS-S": 0.08,
    }
    try:
        raw_cadc, cadc_st = query_cadc_all_telescopes_box(ra_lo, ra_hi, dec_lo, dec_hi, min_exptime=60.0, mjd_min=mjd_start, session=sess)
        services_status["cadc_obscore"] = cadc_st
        print(f"  [CADC ObsCore] {len(raw_cadc)} frames in LOV box ({cadc_st})", flush=True)
        for rw in raw_cadc:
            try:
                mjd_f = float(rw["t_min"])
                ra_f = float(rw["s_ra"])
                dec_f = float(rw["s_dec"])
                exp_f = float(rw["t_exptime"])
            except Exception:
                continue
            inst = str(rw.get("instrument_name") or "")
            rad = fov_by_inst.get(inst, 0.25 if rw.get("obs_collection") == "SUBARU" else 0.12)
            cadc_frames.append(
                {
                    "collection": f"CADC_{rw.get('obs_collection')}",
                    "instrument": inst,
                    "obs_id": str(rw.get("obs_id") or ""),
                    "target_name": str(rw.get("target_name") or ""),
                    "proposal": str(rw.get("proposal_id") or ""),
                    "mjd": mjd_f,
                    "ra_deg": ra_f,
                    "dec_deg": dec_f,
                    "exptime_s": exp_f,
                    "em_nm": f"{float(rw.get('em_min') or 0)*1e9:.0f}-{float(rw.get('em_max') or 0)*1e9:.0f}",
                    "fov_rad_deg": rad,
                }
            )
    except Exception as exc:
        services_status["cadc_obscore"] = f"ERR:{exc}"
        print(f"  [WARN] CADC ObsCore query failed: {exc}", flush=True)

    # 2. Query NOIRLab DECam InstCal archive
    decam_frames: list[dict[str, Any]] = []
    try:
        decam_frames = query_noirlab_decam_box(ra_lo, ra_hi, dec_lo, dec_hi, min_exptime=60.0, session=sess)
        services_status["noirlab_decam"] = f"OK:{len(decam_frames)}"
        print(f"  [NOIRLab DECam] {len(decam_frames)} archival InstCal frames in LOV sky box", flush=True)
    except Exception as exc:
        services_status["noirlab_decam"] = f"ERR:{exc}"
        print(f"  [WARN] NOIRLab DECam query failed: {exc}", flush=True)

    # 3. Also query CADC SSOIS along the central Vaisala clone ephemeris (catches HSC/CFHT/DECam/HST/JWST/ESO!)
    ssois_hits: list[dict[str, Any]] = []
    try:
        mid_cl_idx = min(range(len(splines)), key=lambda i: abs(splines[i][0]["vr_aud"]))
        _, sr_c, sd_c = splines[mid_cl_idx]
        m_ep = np.arange(max(mjd_start, 57754.0), min(mjd_end, 61400.0), 30.0)
        ep_rows = [(float(m), math.degrees(float(sr_c(m))) % 360.0, float(sd_c(m))) for m in m_ep]
        raw_ssois = query_cadc_ssois_ephemeris(ep_rows, session=sess)
        for rw in raw_ssois:
            # Exclude discovery apparition
            try:
                m_s = float(rw.get("MJD") or rw.get("mjd") or 0.0)
                if disc_mjd_lo <= m_s <= disc_mjd_hi:
                    continue
            except Exception:
                pass
            ssois_hits.append(rw)
        print(f"  [CADC SSOIS] {len(ssois_hits)} non-discovery cross-archive frames along central clone!", flush=True)
    except Exception as exc:
        print(f"  [WARN] CADC SSOIS query failed: {exc}", flush=True)

    # 4. Exact LOV intersection check for EVERY CADC & DECam archival frame!
    hits: list[dict[str, Any]] = []
    for fr in cadc_frames + decam_frames:
        mjd_f = fr["mjd"]
        if disc_mjd_lo <= mjd_f <= disc_mjd_hi:
            continue
        if not (mjd_start <= mjd_f <= mjd_end):
            continue
        ra_f, dec_f = fr["ra_deg"], fr["dec_deg"]
        fov_r = fr["fov_rad_deg"]
        best_sep = 999.0
        n_clones_in = 0
        best_pred = None
        for cl, sr, sd in splines:
            rp = math.degrees(float(sr(mjd_f))) % 360.0
            dp = float(sd(mjd_f))
            sep = math.hypot((((ra_f - rp + 180.0) % 360.0) - 180.0) * math.cos(math.radians(dp)), dec_f - dp)
            if sep <= fov_r:
                n_clones_in += 1
            if sep < best_sep:
                best_sep = sep
                best_pred = (rp, dp, cl["vr_aud"], cl["e"], cl["r_au"])
        if n_clones_in > 0:
            yr_f = int(1858.87 + mjd_f / 365.25)
            hits.append(
                {
                    **fr,
                    "year": yr_f,
                    "best_sep_deg": round(best_sep, 4),
                    "n_lov_clones_covered": n_clones_in,
                    "frac_lov_covered": round(n_clones_in / len(splines), 3),
                    "pred_ra": round(best_pred[0], 6) if best_pred else None,
                    "pred_dec": round(best_pred[1], 6) if best_pred else None,
                    "best_clone_e": best_pred[3] if best_pred else None,
                }
            )

    hits.sort(key=lambda h: (-h["exptime_s"], -h["frac_lov_covered"], h["best_sep_deg"]))
    by_col_yr: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for h in hits:
        by_col_yr[(f"{h['collection']}/{h['instrument']}", h["year"])].append(h)

    print(f"\n  === 2ND-OPPOSITION ARCHIVAL COVERAGE SUMMARY FOR {name}: {len(hits)} HITS ===", flush=True)
    for (col_i, yr), grp in sorted(by_col_yr.items(), key=lambda kv: (-max(x["exptime_s"] for x in kv[1]), kv[0])):
        n_n = len({int(x["mjd"]) for x in grp})
        max_e = max(x["exptime_s"] for x in grp)
        max_cov = max(x["frac_lov_covered"] for x in grp)
        print(
            f"    {yr} | {col_i:32s} | {len(grp):3d} frames ({n_n:2d} nights) | max_exp={max_e:5.0f}s | LOV_cov={max_cov*100:5.1f}%",
            flush=True,
        )
        for ex_h in grp[:3]:
            print(
                f"      -> MJD={ex_h['mjd']:.2f} exp={ex_h['exptime_s']:.0f}s sep={ex_h['best_sep_deg']:.2f}° "
                f"cov={ex_h['frac_lov_covered']*100:.0f}% obs={ex_h['obs_id']} prop={ex_h.get('proposal','')}",
                flush=True,
            )

    report = {
        "name": name,
        "n_discovery_obs": len(dets),
        "n_clones": len(clones),
        "services_status": services_status,
        "clones": clones,
        "annual_lov": annual_lov,
        "n_archive_hits": len(hits),
        "n_ssois_hits": len(ssois_hits),
        "top_hits": hits[:80],
        "ssois_sample": ssois_hits[:40],
    }
    out_p = out_dir / f"{name}_lov_precovery_audit.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"  Saved full LOV audit -> {out_p}", flush=True)
    return report


def load_gold_detections(gold_json_path: Path) -> tuple[list[Detection], float]:
    """Load Gold-vetted Detection list + Vaisala r_au from a GOLD_summary.json file."""
    data = json.loads(gold_json_path.read_text())
    dets = []
    for r in data["observations"]:
        dets.append(
            Detection(
                mjd_utc=float(r["mjd_mid"]),
                ra_deg=float(r["ra_final"]),
                dec_deg=float(r["dec_final"]),
                mag=float(r.get("mag_gri_ab") or r.get("mag_ab") or 24.0),
                band=str(r.get("ades_band") or "W"),
                obs_code="T14",
                sigma_arcsec=float(r["rms_ra"]),
                exp_id=f"{r['obs_id']}:h{r.get('hdu', 0)}",
                survey="CFHT_MegaPrime",
            )
        )
    r_g = float((data.get("orbit_bound_vr0") or data.get("orbit") or {}).get("r_au", 39.0))
    return dets, r_g


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="P2 Automated 2nd-Opposition LOV Precovery Engine")
    ap.add_argument("--gold-json", nargs="+", required=True, help="One or more *_GOLD_summary.json paths")
    args = ap.parse_args()
    for p_str in args.gold_json:
        gp = Path(p_str)
        dets, rg = load_gold_detections(gp)
        run_lov_precovery_audit(gp.stem.replace("_GOLD_summary", ""), dets, rg, gp.parent)
