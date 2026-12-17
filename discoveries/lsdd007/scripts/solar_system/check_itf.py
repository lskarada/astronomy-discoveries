"""Fast local checker against the official IAU MPC Isolated Tracklet File (mpc_itf.txt.gz).

Given a candidate's fitted 8-planet N-body orbit (or list of Detection epochs):
  1. Checks whether any ITF tracklet coincides with the candidate's discovery epochs
     (verifying true zero-prior-entry first discovery, not an ITF re-linkage).
  2. Checks whether any orphan ITF tracklet from other years lies along the candidate's
     propagated N-body sky trajectory (bonus multi-opposition recovery!).
"""

from __future__ import annotations

import gzip
import math
from pathlib import Path
from typing import Any

import numpy as np
from astropy.time import Time

from .orbit_math import (
    Detection,
    build_perturber_interpolator,
    observer_barycentric_au,
    predict_astrometry_nbody,
)

ITF_GZ_PATH = Path(__file__).resolve().parents[1] / "data" / "solar_system" / "mpc_itf.txt.gz"


def _parse_mpc80_line(line: str) -> tuple[str, float, float, float, str, str] | None:
    if len(line) < 80:
        return None
    try:
        trk = line[5:12].strip() or line[0:12].strip()
        yr = int(line[15:19])
        mo = int(line[20:22])
        day = float(line[23:32])
        rh = int(line[32:34])
        rm = int(line[35:37])
        rs = float(line[38:44])
        dsign = -1.0 if line[44] == "-" else 1.0
        dd = int(line[45:47])
        dm = int(line[48:50])
        ds = float(line[51:56])
        ra = 15.0 * (rh + rm / 60.0 + rs / 3600.0)
        dec = dsign * (dd + dm / 60.0 + ds / 3600.0)
        day_int = int(math.floor(day))
        day_frac = day - day_int
        t = Time(f"{yr:04d}-{mo:02d}-{day_int:02d}T00:00:00", format="isot", scale="utc")
        mjd = float(t.mjd) + day_frac
        mag_str = line[65:71].strip()
        stn = line[77:80].strip()
        return trk, mjd, ra, dec, mag_str, stn
    except Exception:
        return None


def check_candidate_against_itf(
    orbit_fit: dict[str, Any],
    detections: list[Detection],
    itf_path: Path = ITF_GZ_PATH,
    discovery_tol_arcsec: float = 15.0,
    orbit_tol_arcsec: float = 30.0,
    year_min: int = 2003,
    year_max: int = 2026,
    ephemeris: str = "builtin",
) -> dict[str, Any]:
    """Scan local mpc_itf.txt.gz for discovery-epoch overlap OR multi-opposition orbit matches."""
    if not itf_path.exists():
        return {"available": False, "reason": f"Missing {itf_path}"}

    state0 = np.array(orbit_fit["state_bary_au_aud"], dtype=float)
    jd_tdb_0 = float(orbit_fit["jd_tdb_0"])

    # Guard against 70-min RK45 stalls on diving/hyperbolic 1-opp fits (q < 12 AU or e >= 0.95):
    # restrict multi-decade propagation to +-1 yr around discovery when the 6-DOF orbit dives inward.
    el_chk = orbit_fit.get("elements_helio") or {}
    q_chk = float(el_chk.get("q_au", 99.0) or 99.0)
    e_chk = float(el_chk.get("e", 0.0) or 0.0)
    mjd_lo_lim = float(Time(f"{year_min}-01-01T00:00:00", format="isot", scale="utc").mjd)
    mjd_hi_lim = float(Time(f"{year_max}-12-31T00:00:00", format="isot", scale="utc").mjd)
    if (not math.isfinite(q_chk)) or q_chk < 12.0 or (not math.isfinite(e_chk)) or e_chk >= 0.95:
        obs_mjds = [float(d.mjd_utc) for d in detections]
        mjd_lo_lim = max(mjd_lo_lim, min(obs_mjds) - 365.0)
        mjd_hi_lim = min(mjd_hi_lim, max(obs_mjds) + 365.0)

    # Precompute coarse yearly bounding box + dense monthly ephemeris for ultra-fast pre-filtering
    grid_mjds = np.arange(mjd_lo_lim, mjd_hi_lim + 1.0, 30.0)
    pert = build_perturber_interpolator(
        min(jd_tdb_0, float(Time(grid_mjds[0], format="mjd").tdb.jd)) - 100.0,
        max(jd_tdb_0, float(Time(grid_mjds[-1], format="mjd").tdb.jd)) + 100.0,
        ephemeris=ephemeris,
    )
    obs_g, _ = observer_barycentric_au(grid_mjds, "500", ephemeris=ephemeris)
    ra_g, dec_g, _ = predict_astrometry_nbody(state0, jd_tdb_0, grid_mjds, obs_g, pert)

    dec_lo = float(np.min(dec_g)) - 1.5
    dec_hi = float(np.max(dec_g)) + 1.5
    # Unwrap RA cleanly for bounding check
    ra_unwrap = np.rad2deg(np.unwrap(np.deg2rad(ra_g)))
    ra_lo_u = float(np.min(ra_unwrap)) - 2.0
    ra_hi_u = float(np.max(ra_unwrap)) + 2.0
    ra_ref = float(np.median(ra_unwrap))

    # Fast single streaming scan over mpc_itf.txt.gz (~5-8s)
    near_rows: list[tuple[str, float, float, float, str, str]] = []
    n_lines = 0
    with gzip.open(itf_path, "rt", encoding="ascii", errors="ignore") as fh:
        for line in fh:
            n_lines += 1
            if len(line) < 80:
                continue
            # Ultra-fast string pre-check on Dec sign/degrees before full parsing
            try:
                dsign = -1 if line[44] == "-" else 1
                d_deg = dsign * int(line[45:47])
                if d_deg < dec_lo - 1.5 or d_deg > dec_hi + 1.5:
                    continue
                r_deg_approx = 15.0 * (int(line[32:34]) + int(line[35:37]) / 60.0)
                dra_u = ((r_deg_approx - ra_ref + 180.0) % 360.0) - 180.0
                r_u = ra_ref + dra_u
                if r_u < ra_lo_u or r_u > ra_hi_u:
                    continue
            except Exception:
                continue
            parsed = _parse_mpc80_line(line)
            if parsed is None:
                continue
            trk, mjd, ra, dec, mag_s, stn = parsed
            if not (grid_mjds[0] <= mjd <= grid_mjds[-1]):
                continue
            # Coarse 0.5-deg check against monthly interpolated ephemeris
            idx = int(np.clip(round((mjd - grid_mjds[0]) / 30.0), 0, len(grid_mjds) - 1))
            cos_d = math.cos(math.radians(dec_g[idx]))
            if math.hypot((((ra - ra_g[idx] + 180.0) % 360.0) - 180.0) * cos_d, dec - dec_g[idx]) <= 1.2:
                near_rows.append(parsed)

    if not near_rows:
        return {
            "available": True,
            "n_itf_lines_scanned": n_lines,
            "n_discovery_overlaps": 0,
            "n_orbit_matches": 0,
            "discovery_overlaps": [],
            "orbit_matches": [],
            "zero_prior_itf": True,
        }

    # Exact topocentric N-body prediction at every surviving nearby ITF observation!
    m_arr = np.array([r[1] for r in near_rows], dtype=float)
    stns = [r[5] if r[5] in ("T14", "T09", "T15", "T16", "T17", "568", "F51", "F52", "I41", "W84", "G96", "703") else "500" for r in near_rows]
    obs_m, _ = observer_barycentric_au(m_arr, stns, ephemeris=ephemeris)
    ra_p, dec_p, _ = predict_astrometry_nbody(state0, jd_tdb_0, m_arr, obs_m, pert)

    disc_mjds = np.array([d.mjd_utc for d in detections], dtype=float)
    disc_overlaps = []
    orbit_matches = []
    for (trk, mjd, ra, dec, mag_s, stn), rp, dp in zip(near_rows, ra_p, dec_p):
        cos_d = math.cos(math.radians(dp))
        sep_as = math.hypot((((ra - rp + 180.0) % 360.0) - 180.0) * cos_d, dec - dp) * 3600.0
        min_dt = float(np.min(np.abs(disc_mjds - mjd))) if len(disc_mjds) > 0 else 1e9
        rec = {
            "trk": trk,
            "mjd_utc": round(mjd, 5),
            "ra_deg": round(ra, 6),
            "dec_deg": round(dec, 6),
            "sep_arcsec": round(sep_as, 2),
            "mag": mag_s,
            "stn": stn,
            "dt_to_disc_days": round(min_dt, 2),
        }
        if min_dt <= 2.0 and sep_as <= discovery_tol_arcsec:
            disc_overlaps.append(rec)
        if sep_as <= orbit_tol_arcsec:
            orbit_matches.append(rec)

    return {
        "available": True,
        "n_itf_lines_scanned": n_lines,
        "n_discovery_overlaps": len(disc_overlaps),
        "n_orbit_matches": len(orbit_matches),
        "discovery_overlaps": disc_overlaps[:20],
        "orbit_matches": orbit_matches[:30],
        "zero_prior_itf": (len(disc_overlaps) == 0 and len(orbit_matches) == 0),
    }
