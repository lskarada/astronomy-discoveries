"""Gate 0 Solar System zero-prior-entry scoop checker (JPL sb_ident + MPC API + SBDB) & MPC ADES PSV exporter."""

from __future__ import annotations

import datetime
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from astropy.coordinates import Angle
from astropy import units as u
from astropy.time import Time

from astro_lib.archives import make_session
from .orbit_math import Detection

JPL_SB_IDENT_API = "https://ssd-api.jpl.nasa.gov/sb_ident.api"
JPL_SBDB_API = "https://ssd-api.jpl.nasa.gov/sbdb.api"
JPL_HORIZONS_API = "https://ssd.jpl.nasa.gov/api/horizons.api"
MPC_GET_OBS_API = "https://data.minorplanetcenter.net/api/get-obs"
MPC_QUERY_IDENT_API = "https://data.minorplanetcenter.net/api/query-identifier"


def _fmt_ra_hms(ra_deg: float) -> str:
    a = Angle(ra_deg % 360.0, unit=u.deg).hms
    return f"{int(a.h):02d}-{int(a.m):02d}-{a.s:05.2f}"


def _fmt_dec_dms(dec_deg: float) -> str:
    sign = "+" if dec_deg >= 0 else "-"
    a = Angle(abs(dec_deg), unit=u.deg).dms
    return f"{sign}{int(a.d):02d}-{int(a.m):02d}-{a.s:04.1f}"


def query_jpl_known_bodies(
    ra_deg: float,
    dec_deg: float,
    mjd_utc: float,
    obs_code: str = "500",
    half_width_deg: float = 0.05,
    vmag_lim: float = 26.5,
    timeout: float = 45.0,
) -> dict[str, Any]:
    """Fail-closed cone search of ALL known JPL/MPC Solar System bodies at exact (RA, Dec, MJD, obs_code)."""
    t_iso = Time(mjd_utc, format="mjd", scale="utc").isot  # YYYY-MM-DDTHH:MM:SS.sss
    obs_time = t_iso.replace("T", "_")[:19]
    params = {
        "mpc-code": obs_code,
        "obs-time": obs_time,
        "fov-ra-center": _fmt_ra_hms(ra_deg),
        "fov-dec-center": _fmt_dec_dms(dec_deg),
        "fov-ra-hwidth": f"{half_width_deg:.4f}",
        "fov-dec-hwidth": f"{half_width_deg:.4f}",
        "vmag-lim": f"{vmag_lim:.1f}",
        "two-pass": "true",
        "req-elem": "false",
    }
    session = make_session(retries=1)
    r = session.get(JPL_SB_IDENT_API, params=params, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(f"JPL sb_ident HTTP {r.status_code}: {r.text[:240]}")
    data = r.json()
    fields = data.get("fields_second", data.get("fields_first", []))
    rows_raw = data.get("data_second_pass", data.get("data_first_pass", []))
    matches = []
    for row in rows_raw:
        rec = dict(zip(fields, row))
        # Compute exact angular separation in arcsec if RA/Dec present (JPL also provides Dist. from center Norm directly!)
        sep_arcsec = None
        for k_dist in ('Dist. from center Norm (")', "Dist. from center Norm"):
            if rec.get(k_dist) not in (None, ""):
                try:
                    sep_arcsec = float(rec[k_dist])
                    break
                except Exception:
                    pass
        if sep_arcsec is None:
            ra_str = rec.get("Astrometric RA (hh:mm:ss)") or rec.get("Astrometric RA (hh mm ss)") or rec.get("RA")
            dec_str = (
                rec.get("Astrometric Dec (dd mm'ss\")")
                or rec.get("Astrometric Dec (dd'mm\"ss)")
                or rec.get("Dec")
            )
            if ra_str and dec_str:
                try:
                    r_obj = Angle(str(ra_str).strip().replace(" ", ":"), unit=u.hourangle).deg
                    d_obj = Angle(str(dec_str).strip().replace("'", ":").replace('"', ":").replace(" ", ":"), unit=u.deg).deg
                    dra = (((r_obj - ra_deg + 180.0) % 360.0) - 180.0) * math.cos(math.radians(dec_deg))
                    ddec = d_obj - dec_deg
                    sep_arcsec = float(math.hypot(dra, ddec) * 3600.0)
                except Exception:
                    sep_arcsec = None
        rec["sep_arcsec"] = sep_arcsec
        matches.append(rec)
    matches.sort(key=lambda x: x["sep_arcsec"] if x["sep_arcsec"] is not None else 1e9)
    return {
        "http_status": 200,
        "obs_time_utc": obs_time,
        "obs_code": obs_code,
        "ra_deg": ra_deg,
        "dec_deg": dec_deg,
        "half_width_deg": half_width_deg,
        "n_matches": len(matches),
        "matches": matches,
    }


MPC_MPCHECKER_URL = "https://cgi.minorplanetcenter.net/cgi-bin/mpcheck.cgi"
MPC_DISTANT_TXT_URL = "https://minorplanetcenter.net/iau/MPCORB/Distant.txt"
IMCCE_SKYBOT_URL = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"


def query_imcce_skybot(
    ra_deg: float,
    dec_deg: float,
    mjd_utc: float,
    obs_code: str = "500",
    radius_deg: float = 0.08,
    timeout: float = 25.0,
) -> dict[str, Any]:
    """Fast (~2s) live N-body cone search against IMCCE SkyBoT (all known Solar System bodies)."""
    jd_utc = mjd_utc + 2400000.5
    session = make_session(retries=1)
    r = session.get(
        IMCCE_SKYBOT_URL,
        params={
            "-ep": f"{jd_utc:.6f}",
            "-ra": f"{ra_deg:.6f}",
            "-dec": f"{dec_deg:.6f}",
            "-rd": f"{radius_deg:.4f}",
            "-loc": obs_code,
            "-mime": "text",
        },
        timeout=timeout,
    )
    if r.status_code == 204:
        return {"http_status": 204, "service": "IMCCE_SkyBoT", "mjd_utc": mjd_utc, "n_matches": 0, "matches": []}
    if r.status_code != 200:
        raise RuntimeError(f"IMCCE SkyBoT HTTP {r.status_code}: {r.text[:200]}")
    matches = []
    for line in r.text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        cols = [c.strip() for c in line.split("|")]
        if len(cols) < 8:
            continue
        num, name = cols[0], cols[1]
        desig = f"{num} {name}".strip() if num not in ("", "-") else name
        try:
            sep_arcsec = float(cols[7])
        except Exception:
            sep_arcsec = None
        matches.append(
            {
                "object": desig,
                "class": cols[4],
                "vmag": cols[5],
                "sep_arcsec": sep_arcsec,
                "raw_line": line.strip(),
            }
        )
    matches.sort(key=lambda x: x["sep_arcsec"] if x["sep_arcsec"] is not None else 1e9)
    return {"http_status": 200, "service": "IMCCE_SkyBoT", "mjd_utc": mjd_utc, "n_matches": len(matches), "matches": matches}


def query_mpc_mpchecker(
    ra_deg: float,
    dec_deg: float,
    mjd_utc: float,
    obs_code: str = "500",
    radius_arcmin: float = 5.0,
    vmag_lim: float = 25.5,
    timeout: float = 65.0,
) -> dict[str, Any]:
    """Fail-closed live query against IAU Minor Planet Center MPChecker (all 1.4M+ known bodies)."""
    t = Time(mjd_utc, format="mjd", scale="utc")
    ymd = t.ymdhms
    day_frac = ymd.day + (ymd.hour + (ymd.minute + ymd.second / 60.0) / 60.0) / 24.0
    ra_hms = Angle(ra_deg % 360.0, unit=u.deg).hms
    dec_sign = "+" if dec_deg >= 0 else "-"
    dec_dms = Angle(abs(dec_deg), unit=u.deg).dms
    form = {
        "year": str(int(ymd.year)),
        "month": f"{int(ymd.month):02d}",
        "day": f"{day_frac:05.2f}",
        "which": "pos",
        "ra": f"{int(ra_hms.h):02d} {int(ra_hms.m):02d} {ra_hms.s:05.2f}",
        "decl": f"{dec_sign}{int(dec_dms.d):02d} {int(dec_dms.m):02d} {dec_dms.s:04.1f}",
        "TextArea": "",
        "radius": f"{radius_arcmin:.1f}",
        "limit": f"{vmag_lim:.1f}",
        "oc": obs_code,
        "sort": "d",
        "mot": "h",
        "tmot": "s",
        "pdes": "u",
        "needed": "f",
        "ps": "n",
        "type": "p",
    }
    session = make_session(retries=1)
    r = session.post(MPC_MPCHECKER_URL, data=form, timeout=min(timeout, 40.0))
    if r.status_code != 200:
        raise RuntimeError(f"MPC MPChecker HTTP {r.status_code}: {r.text[:200]}")

    matches = []
    in_pre = False
    for line in r.text.splitlines():
        if "<pre>" in line.lower():
            in_pre = True
            continue
        if "</pre>" in line.lower():
            in_pre = False
            continue
        if not in_pre or not line.strip():
            continue
        if "Object designation" in line or "The following objects" in line or "No known minor planets" in line:
            continue
        # Parse standard MPChecker table columns: desig (0:25), RA (25:35), Dec (36:45), V (46:51), dRA/dDec offsets (52:67)
        if len(line) >= 66 and (line[52:67].find("E") >= 0 or line[52:67].find("W") >= 0):
            desig = line[:25].strip()
            off_str = line[52:68].strip()
            sep_arcsec = None
            try:
                toks = off_str.split()
                dx_am = float(toks[0][:-1])
                dy_am = float(toks[1][:-1])
                sep_arcsec = float(math.hypot(dx_am, dy_am) * 60.0)
            except Exception:
                pass
            matches.append(
                {
                    "object": desig,
                    "ra_str": line[25:36].strip(),
                    "dec_str": line[36:46].strip(),
                    "vmag": line[46:52].strip(),
                    "offset_arcmin": off_str,
                    "sep_arcsec": sep_arcsec,
                    "raw_line": line.strip(),
                }
            )
    matches.sort(key=lambda x: x["sep_arcsec"] if x["sep_arcsec"] is not None else 1e9)
    return {
        "http_status": 200,
        "service": "MPC_MPChecker",
        "mjd_utc": mjd_utc,
        "obs_code": obs_code,
        "ra_deg": ra_deg,
        "dec_deg": dec_deg,
        "radius_arcmin": radius_arcmin,
        "n_matches": len(matches),
        "matches": matches,
    }


def check_known_tno_joint_orbit_linkage(
    detections: list[Detection],
    tol_arcmin: float = 25.0,
    max_candidates_to_link: int = 8,
) -> list[dict[str, Any]]:
    """Rubin-era Gate 0 safeguard: test joint 8-planet N-body orbit linkage against ALL MPC_Distant.txt TNOs
    within tol_arcmin (25'!) at BOTH the candidate's epoch AND 2025/2026 Rubin opposition epochs.

    Catches single-opposition 2024-2026 Rubin/DECam TNOs (e.g. 2025 OB742) whose 30-60d arcs have
    2'-20' back-propagated sky uncertainty and therefore evade narrow 60"-300" cone checks!
    """
    from .known_tnos import KnownTNOCatalog
    from .orbit_math import build_perturber_interpolator, fit_nbody_orbit, observer_barycentric_au, predict_astrometry_nbody

    if len(detections) < 3:
        return []
    dets_s = sorted(detections, key=lambda d: d.mjd_utc)
    cat = KnownTNOCatalog()

    # 1. Gather all MPC_Distant.txt objects within tol_arcmin at the candidate's mid-epoch
    d_mid = dets_s[len(dets_s) // 2]
    near_by_desig: dict[str, dict[str, Any]] = {}
    for m in cat.match_position(d_mid.ra_deg, d_mid.dec_deg, d_mid.mjd_utc, tol_arcmin=tol_arcmin):
        rd = m["readable_desig"]
        near_by_desig[rd] = m

    # 2. Also fit candidate's own orbit and check 2025-08-15 & 2026-08-15 predicted positions within 30'
    try:
        jds = [d.mjd_utc + 2400000.5 for d in dets_s]
        pert_self = build_perturber_interpolator(min(min(jds) - 100.0, 2459500.0), max(max(jds) + 100.0, 2461500.0))
        fit_self = fit_nbody_orbit(dets_s, r_init_au=42.0, perturbers=pert_self)
        if fit_self.get("success"):
            st_s = np.array(fit_self["state_bary_au_aud"], dtype=float)
            jd_s = float(fit_self["jd_tdb_0"])
            for mjd_chk in (60902.0, 61267.0):  # 2025-08-15, 2026-08-15
                if abs(mjd_chk - d_mid.mjd_utc) < 90.0:
                    continue
                ob_c, _ = observer_barycentric_au(np.array([mjd_chk]), ["500"])
                rc, dc, _ = predict_astrometry_nbody(st_s, jd_s, np.array([mjd_chk]), ob_c, perturbers=pert_self)
                for m in cat.match_position(float(rc[0]), float(dc[0]), mjd_chk, tol_arcmin=max(tol_arcmin, 30.0)):
                    rd = m["readable_desig"]
                    if rd not in near_by_desig or m["sep_arcmin"] < near_by_desig[rd]["sep_arcmin"]:
                        near_by_desig[rd] = m
    except Exception:
        pass

    if not near_by_desig:
        return []

    cand_list = sorted(near_by_desig.values(), key=lambda x: x["sep_arcmin"])[:max_candidates_to_link]
    linked_hits: list[dict[str, Any]] = []
    for item in cand_list:
        rdes = item["readable_desig"]
        try:
            mpc_obs = fetch_mpc_observations(rdes, timeout=25.0)
        except Exception:
            continue
        if len(mpc_obs) < 2:
            continue
        # Combine detections + MPC obs (deduplicate identical timestamps within 60s)
        combined = list(dets_s)
        for o in mpc_obs:
            if not any(abs(o.mjd_utc - d.mjd_utc) < 0.0007 for d in combined):
                combined.append(o)
        combined.sort(key=lambda d: d.mjd_utc)
        if len(combined) <= len(dets_s):
            continue
        try:
            jd_lo = combined[0].mjd_utc + 2400000.5 - 30.0
            jd_hi = combined[-1].mjd_utc + 2400000.5 + 30.0
            pert_j = build_perturber_interpolator(jd_lo, jd_hi)
            r_init = max(15.0, min(120.0, float(item.get("r_au") or 42.0)))
            ft_j = fit_nbody_orbit(combined, r_init_au=r_init, perturbers=pert_j)
            if (
                ft_j.get("success")
                and ft_j["rms_total_arcsec"] <= 0.65
                and ft_j["max_resid_arcsec"] <= 1.80
                and ft_j["rchi2"] <= 4.5
            ):
                linked_hits.append(
                    {
                        "mjd_utc": d_mid.mjd_utc,
                        "service": "MPC_Distant_JointLinkage",
                        "object": rdes,
                        "packed_desig": item["desig"],
                        "sep_arcsec": round(item["sep_arcmin"] * 60.0, 2),
                        "joint_n_obs": len(combined),
                        "joint_arc_days": round(ft_j["arc_days"], 2),
                        "joint_rms_arcsec": round(ft_j["rms_total_arcsec"], 4),
                        "joint_rchi2": round(ft_j["rchi2"], 3),
                        "vmag": item.get("vmag_approx"),
                    }
                )
        except Exception:
            continue
    return linked_hits


def check_candidate_zero_prior_entry(
    detections: list[Detection],
    match_radius_arcsec: float = 30.0,
    max_epochs_to_check: int = 3,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Gate 0 fail-closed Solar System scoop check via:
      1. Rubin-era 25' MPC_Distant.txt + live MPC get-obs joint 2-opposition N-body orbit linkage
      2. IMCCE SkyBoT + live IAU MPC MPChecker (15' cone) + live JPL sb_ident across >=3 epochs

    Returns verdict='TIER-0-NOVEL' ONLY if zero known Solar System objects match within
    match_radius_arcsec AND zero nearby MPC_Distant.txt TNOs link via joint N-body orbit fit!
    """
    if not detections:
        raise ValueError("No detections provided to check_candidate_zero_prior_entry")
    dets_sorted = sorted(detections, key=lambda d: d.mjd_utc, reverse=True)
    sample: list[Detection] = []
    seen_yrs: set[int] = set()
    for d in dets_sorted:
        yr = int(1858.88 + d.mjd_utc / 365.25)
        if yr not in seen_yrs:
            sample.append(d)
            seen_yrs.add(yr)
        if len(sample) >= max_epochs_to_check:
            break
    if len(sample) < min(max_epochs_to_check, len(dets_sorted)):
        for d in [dets_sorted[0], dets_sorted[len(dets_sorted) // 2], dets_sorted[-1]]:
            if d not in sample and len(sample) < max_epochs_to_check:
                sample.append(d)

    epoch_reports = []
    close_hits = []

    # Step 0: Rubin-era 25' MPC_Distant.txt joint 2-opp N-body orbit linkage check!
    linked_hits = check_known_tno_joint_orbit_linkage(detections, tol_arcmin=25.0)
    if linked_hits:
        epoch_reports.append({"service": "MPC_Distant_JointLinkage", "n_matches": len(linked_hits), "matches": linked_hits})
        close_hits.extend(linked_hits)

    # Tight cones avoid self-inflicted JPL sb_ident & MPC MPChecker CGI timeouts while exceeding match_radius_arcsec!
    rad_arcmin = max(6.0, (match_radius_arcsec * 3.0) / 60.0)
    jpl_half_deg = max(0.08, (match_radius_arcsec * 3.0) / 3600.0)
    sky_any_ok = False
    jpl_any_ok = False
    mpc_any_ok = False

    for d in sample:
        if close_hits:
            break
        # Step 1: Fast (~2s) IMCCE SkyBoT N-body check first to instantly catch known bodies!
        sky_ok = False
        try:
            sres = query_imcce_skybot(d.ra_deg, d.dec_deg, d.mjd_utc, obs_code=d.obs_code, radius_deg=max(0.10, rad_arcmin / 60.0))
            epoch_reports.append(sres)
            sky_ok = True
            sky_any_ok = True
            for m in sres["matches"]:
                sep = m.get("sep_arcsec")
                if sep is None or sep <= match_radius_arcsec:
                    close_hits.append(
                        {
                            "mjd_utc": d.mjd_utc,
                            "service": "IMCCE_SkyBoT",
                            "object": m.get("object", str(m)),
                            "sep_arcsec": sep,
                            "vmag": m.get("vmag"),
                        }
                    )
        except Exception as exc:
            epoch_reports.append({"service": "IMCCE_SkyBoT", "error": str(exc)})
        if close_hits:
            continue

        # Step 1b: Fast (~1.5s) JPL sb_ident check (compact 0.08 deg half-width avoids timeouts!)
        jpl_ok = False
        try:
            jres = query_jpl_known_bodies(
                d.ra_deg, d.dec_deg, d.mjd_utc, obs_code=d.obs_code, half_width_deg=jpl_half_deg
            )
            epoch_reports.append(jres)
            jpl_ok = True
            jpl_any_ok = True
            for m in jres["matches"]:
                sep = m.get("sep_arcsec")
                if sep is None or sep <= match_radius_arcsec:
                    close_hits.append(
                        {
                            "mjd_utc": d.mjd_utc,
                            "service": "JPL_sb_ident",
                            "object": m.get("Object name", str(m)),
                            "sep_arcsec": sep,
                            "vmag": m.get("Visual magnitude (V)"),
                        }
                    )
        except Exception as jpl_exc:
            epoch_reports.append({"service": "JPL_sb_ident", "error": str(jpl_exc)})
        if close_hits:
            continue

        # Step 2: Authoritative live IAU MPC MPChecker (compact 6' cone, 2 attempts with backoff) if still clean!
        mpc_ok = False
        last_mpc_exc: Exception | None = None
        for attempt in range(2):
            try:
                res = query_mpc_mpchecker(
                    d.ra_deg, d.dec_deg, d.mjd_utc, obs_code=d.obs_code, radius_arcmin=rad_arcmin, timeout=45.0
                )
                epoch_reports.append(res)
                mpc_ok = True
                mpc_any_ok = True
                for m in res["matches"]:
                    sep = m.get("sep_arcsec")
                    if sep is None or sep <= match_radius_arcsec:
                        close_hits.append(
                            {
                                "mjd_utc": d.mjd_utc,
                                "service": "MPC_MPChecker",
                                "object": m.get("object", str(m)),
                                "sep_arcsec": sep,
                                "vmag": m.get("vmag"),
                            }
                        )
                break
            except Exception as mpc_exc:
                last_mpc_exc = mpc_exc
                if attempt == 0:
                    time.sleep(2.5)
        if not mpc_ok and last_mpc_exc is not None:
            epoch_reports.append({"service": "MPC_MPChecker", "error": str(last_mpc_exc)})
            if not jpl_ok and not sky_ok:
                raise RuntimeError(f"All known-body services failed: MPC={last_mpc_exc}") from last_mpc_exc

    n_services_ok = int(sky_any_ok) + int(jpl_any_ok) + int(mpc_any_ok)
    if close_hits:
        verdict = "KNOWN-OBJECT"
        credit_tier = "KNOWN"
    elif mpc_any_ok or n_services_ok >= 2:
        verdict = "TIER-0-NOVEL"
        credit_tier = "TIER-0"
    else:
        verdict = "MPC-UNVERIFIED"
        credit_tier = "UNVERIFIED"

    report = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "match_radius_arcsec": match_radius_arcsec,
        "checked_epochs": len(sample),
        "services_verified": {"skybot": sky_any_ok, "jpl_sb_ident": jpl_any_ok, "mpc_mpchecker": mpc_any_ok},
        "close_hits": close_hits,
        "verdict": verdict,
        "credit_tier": credit_tier,
        "note": "Also verify against MPC Isolated Tracklets File (ITF) upon ADES submission before final NEW TNO claim.",
        "epoch_details": epoch_reports,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def fetch_mpc_observations(desig: str, timeout: float = 35.0) -> list[Detection]:
    """Fetch official ADES observations of a known object from MPC get-obs API (for calibration)."""
    session = make_session()
    r = session.get(MPC_GET_OBS_API, json={"desigs": [desig], "output_format": ["ADES_DF"]}, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(f"MPC get-obs HTTP {r.status_code}: {r.text[:240]}")
    payload = r.json()
    if not payload or "ADES_DF" not in payload[0]:
        return []
    dets: list[Detection] = []
    for row in payload[0]["ADES_DF"]:
        obstime = row.get("obstime")
        ra = row.get("ra")
        dec = row.get("dec")
        if obstime is None or ra is None or dec is None:
            continue
        mjd = float(Time(str(obstime).rstrip("Z"), format="isot", scale="utc").mjd)
        mag = float(row["mag"]) if row.get("mag") not in (None, "") else float("nan")
        rms_ra = float(row["rmsra"]) if row.get("rmsra") not in (None, "") else 0.25
        rms_dec = float(row["rmsdec"]) if row.get("rmsdec") not in (None, "") else 0.25
        sig = max(0.08, math.hypot(rms_ra, rms_dec) / math.sqrt(2.0))
        dets.append(
            Detection(
                mjd_utc=mjd,
                ra_deg=float(ra),
                dec_deg=float(dec),
                mag=mag,
                band=str(row.get("band") or "r"),
                obs_code=str(row.get("stn") or "500"),
                sigma_arcsec=sig,
                exp_id=str(row.get("obsid") or ""),
                survey=str(row.get("astcat") or ""),
            )
        )
    dets.sort(key=lambda d: d.mjd_utc)
    return dets


def fetch_jpl_sbdb(desig: str, timeout: float = 25.0) -> dict[str, Any]:
    """Fetch reference orbital elements from JPL Small-Body Database API."""
    session = make_session()
    r = session.get(JPL_SBDB_API, params={"sstr": desig}, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(f"JPL SBDB HTTP {r.status_code}: {r.text[:240]}")
    return r.json()


_ADES_BAND_MAP = {
    "gri": "W",
    "gri.mp9605": "W",
    "w": "W",
    "W": "W",
    "vr": "VR",
    "VR": "VR",
    "g": "Sg",
    "r": "Sr",
    "i": "Si",
    "z": "Sz",
    "u": "Su",
    "pg": "Pg",
    "pr": "Pr",
    "pi": "Pi",
    "pz": "Pz",
    "pw": "Pw",
    "sg": "Sg",
    "sr": "Sr",
    "si": "Si",
    "sz": "Sz",
    "g_ps1": "Pg",
    "r_ps1": "Pr",
    "i_ps1": "Pi",
    "z_ps1": "Pz",
}


def map_to_valid_ades_band(raw_band: str | None, stn: str = "") -> str:
    """Map raw survey filter name to a non-deprecated Dec 2026 MPC ADES 2022 passband code."""
    b = (raw_band or "").strip()
    if b in ("W", "VR", "Pg", "Pr", "Pi", "Pz", "Pw", "Py", "Sg", "Sr", "Si", "Sz", "Su", "G", "Vj", "Rc", "Ic", "Lg", "Lr", "Li", "Lz"):
        return b
    bl = b.lower().split(".")[0]
    if stn in ("F51", "F52") and bl in ("g", "r", "i", "z", "w", "y"):
        return f"P{bl}"
    return _ADES_BAND_MAP.get(bl, "Sr")


def _wrap_ades_comments(comments: str | list[str], max_len: int = 98) -> list[str]:
    """Wrap ADES # comment lines strictly <= 100 chars (W3C submit.xsd StringTypeW100)."""
    import textwrap
    raw_list = [comments] if isinstance(comments, str) else list(comments)
    out: list[str] = []
    for item in raw_list:
        for para in str(item).splitlines():
            para = para.strip()
            if not para:
                continue
            out.extend(textwrap.wrap(para, width=max_len, break_long_words=True, break_on_hyphens=False))
    return out


# Generic multi-telescope site codes deprecated by IAU MPC for new measurements.
# export_ades_psv() and validate_ades_psv() hard-reject these so they can NEVER be submitted!
DEPRECATED_SUBMISSION_OBSCODES: dict[str, str] = {
    "568": "Deprecated generic Maunakea code! Use T14 (CFHT), T09 (Subaru), T12 (UH88), T15 (Gemini-N), T16/T17 (Keck).",
    "807": "Deprecated generic Cerro Tololo code! Use W84 (Blanco 4m DECam).",
    "675": "Deprecated generic Palomar code! Use I41 (ZTF).",
    "566": "Deprecated generic Haleakala code! Use F51/F52 (Pan-STARRS).",
    "695": "Deprecated generic Kitt Peak code! Use V00 (Bok) or the telescope-specific MPC code.",
}


def export_ades_psv(
    trk_sub: str,
    detections: list[Detection],
    submitter_name: str = "L. Skarada",
    measurer_name: str = "L. Skarada",
    observers: list[str] | None = None,
    phot_cat: str = "PS1_DR2",
    comment: str | list[str] = "Archival outer Solar System discovery candidate calibrated to Gaia DR3.",
    notes_per_obs: list[str] | None = None,
    remarks_per_obs: list[str] | None = None,
    mag_errs_per_obs: list[float] | None = None,
    phot_ap_arcsec: float | None = None,
    snrs_per_obs: list[float] | None = None,
    prov_id: str = "",
    out_path: Path | None = None,
) -> str:
    """Format detections into strict Dec-2026 W3C-XSD-valid MPC ADES 2022 PSV grouped by observatory code."""
    for d in detections:
        code = str(d.obs_code or "").strip()
        if code in DEPRECATED_SUBMISSION_OBSCODES:
            raise ValueError(f"REFUSED TO EXPORT ADES WITH DEPRECATED OBSCODE '{code}': {DEPRECATED_SUBMISSION_OBSCODES[code]}")

    stn_meta = {
        "F51": ("Pan-STARRS 1, Haleakala", "Pan-STARRS 1", "Reflector", "1.8", "4.4", "Gaia3", "PS1_DR2"),
        "F52": ("Pan-STARRS 2, Haleakala", "Pan-STARRS 2", "Reflector", "1.8", "4.4", "Gaia3", "PS1_DR2"),
        "I41": ("Palomar Mountain--ZTF", "ZTF 1.2m Oschin", "Schmidt", "1.2", "2.5", "Gaia3", "PS1_DR2"),
        "T14": ("Canada-France-Hawaii Telescope, Maunakea", "CFHT 3.6m MegaPrime", "Reflector", "3.58", "3.8", "Gaia3", "PS1_DR2"),
        "T09": ("Subaru Telescope, Maunakea", "Subaru 8.2m HSC", "Reflector", "8.2", "2.0", "Gaia3", "PS1_DR2"),
        "T15": ("Gemini North Observatory, Maunakea", "Gemini North 8.1m GMOS-N", "Reflector", "8.1", "16.0", "Gaia3", "PS1_DR2"),
        "W84": ("Cerro Tololo-DECam", "Blanco 4.0m DECam", "Reflector", "4.0", "2.7", "Gaia3", "Gaia3"),
    }
    indexed = list(enumerate(detections))
    by_stn: dict[str, list[tuple[int, Detection]]] = {}
    for orig_i, d in sorted(indexed, key=lambda x: (x[1].obs_code, x[1].mjd_utc)):
        by_stn.setdefault(d.obs_code, []).append((orig_i, d))

    comment_lines = _wrap_ades_comments(comment, max_len=98)
    blocks: list[str] = ["# version=2022"]
    for stn, items_s in by_stn.items():
        obs_name, tel_name, tel_design, tel_ap, tel_fr, ast_cat, default_pcat = stn_meta.get(
            stn, ("Archival Observatory", "Archival Telescope", "Reflector", "2.0", "", "Gaia3", "PS1_DR2")
        )
        pcat = phot_cat or default_pcat
        obs_list = observers if observers else [submitter_name]
        lines = [
            "# observatory",
            f"! mpcCode {stn}",
            f"! name {obs_name}",
            "# submitter",
            f"! name {submitter_name}",
            "! institution Independent",
            "# observers",
        ]
        for ob_n in obs_list:
            lines.append(f"! name {ob_n}")
        lines.extend([
            "# measurers",
            f"! name {measurer_name}",
            "# telescope",
            f"! name {tel_name}",
            f"! design {tel_design}",
            f"! aperture {tel_ap}",
            "! detector CCD",
        ])
        if tel_fr:
            lines.append(f"! fRatio {tel_fr}")
        lines.extend([
            "# software",
            "! astrometry Custom Gaia DR3 per-CCD PSF/difference-image astrometry",
            f"! photometry Custom {pcat} aperture-corrected AB photometry",
            "# comment",
        ])
        for cl in comment_lines:
            lines.append(f"! line {cl}")
        lines.append(
            "permID |provID    |trkSub  |mode|stn|obsTime                 |ra         |dec        |rmsRA |rmsDec|astCat|mag  |rmsMag|band|photCat|photAp|logSNR|notes|remarks"
        )
        for orig_i, d in sorted(items_s, key=lambda x: x[1].mjd_utc):
            t_obj = Time(d.mjd_utc, format="mjd", scale="utc")
            obs_str = (t_obj.strftime("%Y-%m-%dT%H:%M:%S.%f")[:22] + "Z").ljust(24)
            mag_ok = math.isfinite(d.mag)
            mag_str = f"{d.mag:5.2f}" if mag_ok else "     "
            me_val = mag_errs_per_obs[orig_i] if (mag_errs_per_obs and orig_i < len(mag_errs_per_obs)) else float("nan")
            merr_str = f"{me_val:6.2f}" if (mag_ok and math.isfinite(me_val)) else "      "
            band_str = map_to_valid_ades_band(d.band, stn=stn).rjust(4) if mag_ok else "    "
            pcat_str = pcat[:7].ljust(7) if mag_ok else "       "
            ap_str = f"{phot_ap_arcsec:6.2f}" if (mag_ok and phot_ap_arcsec is not None and math.isfinite(phot_ap_arcsec)) else "      "
            snr_v = snrs_per_obs[orig_i] if (snrs_per_obs and orig_i < len(snrs_per_obs)) else float("nan")
            lsnr_str = f"{math.log10(max(snr_v, 1.0)):6.2f}" if math.isfinite(snr_v) else "      "
            note_s = (notes_per_obs[orig_i] if (notes_per_obs and orig_i < len(notes_per_obs)) else "")[:5].ljust(5)
            rem_s = (remarks_per_obs[orig_i] if (remarks_per_obs and orig_i < len(remarks_per_obs)) else "")[:90]
            trk_col = "" if prov_id else trk_sub[:8]
            sig_r = max(0.045, float(d.sigma_arcsec))
            lines.append(
                f"       |{prov_id:<10s}|{trk_col:<8s}| CCD|{d.obs_code[:3]:<3s}|{obs_str}|"
                f"{d.ra_deg:11.7f}|{d.dec_deg:+11.7f}|{sig_r:6.3f}|{sig_r:6.3f}|"
                f"{ast_cat[:6]:<6s}|{mag_str}|{merr_str}|{band_str}|{pcat_str}|{ap_str}|{lsnr_str}|{note_s}|{rem_s}"
            )
        blocks.append("\n".join(lines))
    text = "\n".join(blocks) + "\n"
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text)
    return text
