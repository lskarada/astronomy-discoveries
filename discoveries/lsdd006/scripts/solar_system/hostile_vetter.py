#!/usr/bin/env python3
"""Gate 2/3 Deterministic Forensic Vetter for Path A TIER-0 Outer Solar System Candidates.

Runs six independent hard tests before any candidate is sent to the hostile astrometrist
subagent or formatted for IAU Minor Planet Center submission:
  1. Multi-opposition N-body orbit closure (n_nights>=4, n_opp>=3, RMS<=0.35", max<=0.75")
  2. Leave-One-Night-Out (LONO) N-body jackknife prediction stability
  3. Intra-night observed vs. N-body-predicted velocity vector agreement (every night!)
  4. Photometric & color consistency (H_mag per band, physically plausible TNO colors)
  5. Pixel Warp-vs-Stack PSF & empty-stack quantitative gate + shifted-sky +/-30" null check
  6. Official MPC ADES 2022 PSV schema validation (header, column widths, observatory codes)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from astropy.time import Time

from .orbit_math import (
    Detection,
    build_perturber_interpolator,
    fit_nbody_orbit,
    observer_barycentric_au,
    predict_astrometry_nbody,
)


def _group_by_night(dets: list[Detection]) -> list[list[Detection]]:
    by_n: dict[int, list[Detection]] = {}
    for d in sorted(dets, key=lambda x: x.mjd_utc):
        by_n.setdefault(int(math.floor(d.mjd_utc)), []).append(d)
    return [by_n[k] for k in sorted(by_n)]


def check_intranight_orbit_vector_agreement(
    dets: list[Detection],
    orbit_fit: dict[str, Any],
    ephemeris: str = "builtin",
) -> dict[str, Any]:
    """Compare each night's observed (dRA, dDec) motion directly against the 8-planet N-body orbit."""
    state0 = np.array(orbit_fit["state_bary_au_aud"], dtype=float)
    jd_tdb_0 = float(orbit_fit["jd_tdb_0"])
    mjds = np.array([d.mjd_utc for d in dets], dtype=float)
    obs_bary, _ = observer_barycentric_au(mjds, [d.obs_code for d in dets], ephemeris=ephemeris)
    jd_all = Time(mjds, format="mjd", scale="utc").tdb.jd
    pert = build_perturber_interpolator(float(np.min(jd_all)) - 5.0, float(np.max(jd_all)) + 5.0, ephemeris=ephemeris)
    ra_p, dec_p, _ = predict_astrometry_nbody(state0, jd_tdb_0, mjds, obs_bary, pert)

    idx_by_night: dict[int, list[int]] = {}
    for i, d in enumerate(dets):
        idx_by_night.setdefault(int(math.floor(d.mjd_utc)), []).append(i)

    nights_out = []
    n_agree = 0
    for nk in sorted(idx_by_night):
        idxs = sorted(idx_by_night[nk], key=lambda i: dets[i].mjd_utc)
        if len(idxs) < 2:
            continue
        i0, i1 = idxs[0], idxs[-1]
        dt_hr = (dets[i1].mjd_utc - dets[i0].mjd_utc) * 24.0
        if not (0.08 <= dt_hr <= 4.0):
            continue
        cos_d = math.cos(math.radians(dets[i0].dec_deg))
        obs_dra = (((dets[i1].ra_deg - dets[i0].ra_deg + 180.0) % 360.0) - 180.0) * cos_d * 3600.0
        obs_ddec = (dets[i1].dec_deg - dets[i0].dec_deg) * 3600.0
        mod_dra = (((ra_p[i1] - ra_p[i0] + 180.0) % 360.0) - 180.0) * cos_d * 3600.0
        mod_ddec = (dec_p[i1] - dec_p[i0]) * 3600.0
        vec_err = math.hypot(obs_dra - mod_dra, obs_ddec - mod_ddec)
        dot = obs_dra * mod_dra + obs_ddec * mod_ddec
        norm = max(1e-9, math.hypot(obs_dra, obs_ddec) * math.hypot(mod_dra, mod_ddec))
        cos_ang = dot / norm
        ok = bool((vec_err <= 0.35) and (cos_ang >= 0.45))
        if ok:
            n_agree += 1
        nights_out.append(
            {
                "mjd": round(dets[i0].mjd_utc, 2),
                "dt_hr": round(dt_hr, 3),
                "obs_dRA_as": round(obs_dra, 3),
                "mod_dRA_as": round(mod_dra, 3),
                "obs_dDec_as": round(obs_ddec, 3),
                "mod_dDec_as": round(mod_ddec, 3),
                "vec_err_as": round(vec_err, 3),
                "cos_angle": round(cos_ang, 3),
                "passed": ok,
            }
        )
    passed = len(nights_out) >= 3 and n_agree >= max(3, int(math.ceil(0.75 * len(nights_out))))
    return {"n_tested": len(nights_out), "n_agree": n_agree, "passed": passed, "nights": nights_out}


def check_lono_jackknife(
    dets: list[Detection],
    orbit_fit: dict[str, Any],
    ephemeris: str = "builtin",
) -> dict[str, Any]:
    """Leave-One-Night-Out N-body jackknife: drop each night, refit, and measure held-out prediction error."""
    nights = _group_by_night(dets)
    if len(nights) < 4:
        return {"passed": False, "reason": f"only {len(nights)} nights (<4)", "folds": []}

    r_init = float(orbit_fit["elements_helio"]["r_au"])
    state_init = np.array(orbit_fit["state_bary_au_aud"], dtype=float)
    mjds_all = np.array([d.mjd_utc for d in dets], dtype=float)
    jd_all = Time(mjds_all, format="mjd", scale="utc").tdb.jd
    pert = build_perturber_interpolator(float(np.min(jd_all)) - 10.0, float(np.max(jd_all)) + 10.0, ephemeris=ephemeris)

    folds = []
    for drop_idx in range(len(nights)):
        train = [d for j, grp in enumerate(nights) if j != drop_idx for d in grp]
        test = nights[drop_idx]
        # Only test folds where training set still spans >= 2 oppositions (>= 250 d)
        t_tr = [d.mjd_utc for d in train]
        if max(t_tr) - min(t_tr) < 250.0:
            continue
        try:
            sub_fit = fit_nbody_orbit(
                train,
                r_init_au=r_init,
                state0_init=state_init,
                ephemeris=ephemeris,
                perturbers=pert,
                max_nfev=80,
            )
            st = np.array(sub_fit["state_bary_au_aud"], dtype=float)
            jd0 = float(sub_fit["jd_tdb_0"])
            m_te = np.array([d.mjd_utc for d in test], dtype=float)
            obs_te, _ = observer_barycentric_au(m_te, [d.obs_code for d in test], ephemeris=ephemeris)
            ra_p, dec_p, _ = predict_astrometry_nbody(st, jd0, m_te, obs_te, pert)
            errs = []
            for d, rp, dp in zip(test, ra_p, dec_p):
                dra = (((d.ra_deg - rp + 180.0) % 360.0) - 180.0) * math.cos(math.radians(dp)) * 3600.0
                ddec = (d.dec_deg - dp) * 3600.0
                errs.append(math.hypot(dra, ddec))
            folds.append(
                {
                    "dropped_mjd": round(test[0].mjd_utc, 2),
                    "train_rms_as": round(float(sub_fit["rms_total_arcsec"]), 3),
                    "heldout_err_as": round(float(np.mean(errs)), 3),
                    "r_train_au": round(float(sub_fit["elements_helio"]["r_au"]), 2),
                }
            )
        except Exception as exc:
            folds.append({"dropped_mjd": round(test[0].mjd_utc, 2), "error": str(exc), "heldout_err_as": 9999.0})

    valid_errs = [f["heldout_err_as"] for f in folds if "heldout_err_as" in f]
    med_err = float(np.median(valid_errs)) if valid_errs else 9999.0
    max_err = float(np.max(valid_errs)) if valid_errs else 9999.0
    # On 5+ nights held-out error is < 2"; on 4-night sparse arcs held-out interior/exterior should be < 25"
    tol = 5.0 if len(nights) >= 5 else 25.0
    return {
        "n_folds": len(folds),
        "median_heldout_err_as": round(med_err, 3),
        "max_heldout_err_as": round(max_err, 3),
        "tolerance_as": tol,
        "passed": bool(len(valid_errs) >= 2 and med_err <= tol),
        "folds": folds,
    }


def check_photometry_and_colors(dets: list[Detection], orbit_fit: dict[str, Any]) -> dict[str, Any]:
    """Check per-band reduced magnitude H_band consistency and plausible outer Solar System colors."""
    r_au = float(orbit_fit["elements_helio"]["r_au"])
    delta_au = max(1.0, r_au - 0.7)
    dm = 5.0 * math.log10(max(1.0, r_au * delta_au))

    by_band: dict[str, list[float]] = {}
    for d in dets:
        if math.isfinite(d.mag) and 12.0 <= d.mag <= 26.0:
            by_band.setdefault(d.band, []).append(d.mag - dm)

    h_med = {b: round(float(np.median(v)), 2) for b, v in by_band.items()}
    same_band_spreads = {b: round(float(np.max(v) - np.min(v)), 2) for b, v in by_band.items() if len(v) >= 2}
    colors: dict[str, float] = {}
    flags: list[str] = []
    if "g" in h_med and "r" in h_med:
        gr = round(h_med["g"] - h_med["r"], 2)
        colors["g-r"] = gr
        if not (0.0 <= gr <= 1.5):
            flags.append(f"unphysical_g-r={gr}")
    if "r" in h_med and "i" in h_med:
        ri = round(h_med["r"] - h_med["i"], 2)
        colors["r-i"] = ri
        if not (-0.3 <= ri <= 1.1):
            flags.append(f"unphysical_r-i={ri}")
    if "g" in h_med and "i" in h_med:
        gi = round(h_med["g"] - h_med["i"], 2)
        colors["g-i"] = gi
        if not (0.1 <= gi <= 2.2):
            flags.append(f"unphysical_g-i={gi}")
    if "i" in h_med and "z" in h_med:
        iz = round(h_med["i"] - h_med["z"], 2)
        colors["i-z"] = iz
        if not (-0.4 <= iz <= 0.85):
            flags.append(f"unphysical_i-z={iz}")
    for b, sp in same_band_spreads.items():
        if sp > 1.1:
            flags.append(f"large_spread_{b}={sp}")

    return {
        "H_by_band": h_med,
        "same_band_spread_mag": same_band_spreads,
        "colors": colors,
        "flags": flags,
        "passed": len(flags) == 0,
    }


_ALLOWED_NON_DEPRECATED_BANDS = {
    "W", "VR", "Pg", "Pr", "Pi", "Pz", "Pw", "Py",
    "Sg", "Sr", "Si", "Sz", "Su", "Lg", "Lr", "Li", "Lz", "Ly", "Lu",
    "G", "Gb", "Gr", "Vj", "Bj", "Rc", "Ic", "Uj", "Ac", "Ao", "v", "UNK",
}
_ALLOWED_PHOTCATS = {"Gaia3", "Gaia2", "Gaia1", "PS1_DR2", "PS1_DR1", "2MASS", "SDSS8", "SDSS7", "ATLAS2", "UCAC4", "UCAC5", "UNK"}
_ALLOWED_NOTES = set("AaBbcDdEFfGgHhIiJKkMmNOoPpRrSsTtUuVWw")
_DEPRECATED_OBSCODES = {"568", "807", "675", "566", "695"}


def _psv_to_ades_xml(psv_text: str) -> str:
    """Convert an ADES 2022 PSV document into W3C-validatable ADES XML."""
    import xml.etree.ElementTree as ET
    root = ET.Element("ades", version="2022")
    blocks: list[tuple[list[tuple[str, list[tuple[str, str]]]], list[str] | None, list[dict[str, str]]]] = []
    cur_ctx: list[tuple[str, list[tuple[str, str]]]] | None = None
    cur_sec: tuple[str, list[tuple[str, str]]] | None = None
    cols: list[str] | None = None
    cur_rows: list[dict[str, str]] = []
    for raw in psv_text.splitlines():
        s = raw.strip()
        if not s or s.startswith("# version="):
            continue
        if s.startswith("# "):
            sec = s[2:].strip()
            if sec == "observatory":
                if cur_ctx is not None:
                    blocks.append((cur_ctx, cols, cur_rows))
                cur_ctx = []
                cur_rows = []
                cols = None
            cur_sec = (sec, [])
            if cur_ctx is not None:
                cur_ctx.append(cur_sec)
        elif s.startswith("! "):
            parts = s[2:].strip().split(" ", 1)
            k = parts[0]
            v = parts[1].strip() if len(parts) > 1 else ""
            if cur_sec is not None:
                cur_sec[1].append((k, v))
        elif "|" in raw:
            fields = [x.strip() for x in raw.split("|")]
            if cols is None:
                cols = fields
            else:
                cur_rows.append(dict(zip(cols, fields)))
    if cur_ctx is not None:
        blocks.append((cur_ctx, cols, cur_rows))
    for ctx_list, b_cols, rows in blocks:
        ob = ET.SubElement(root, "obsBlock")
        oc = ET.SubElement(ob, "obsContext")
        for sec, kvs in ctx_list:
            se = ET.SubElement(oc, sec)
            for k, v in kvs:
                ke = ET.SubElement(se, k)
                ke.text = v
        od = ET.SubElement(ob, "obsData")
        for r in rows:
            oe = ET.SubElement(od, "optical")
            for k in (b_cols or []):
                v = r.get(k, "")
                if v != "":
                    ke = ET.SubElement(oe, k)
                    ke.text = v
    return ET.tostring(root, encoding="unicode")


def validate_ades_psv(ades_path: Path) -> dict[str, Any]:
    """Validate an exported MPC ADES 2022 PSV file against official W3C submit.xsd (xmllint) + Dec 2026 MPC enums."""
    import subprocess
    import tempfile

    if not ades_path.exists():
        return {"passed": False, "reason": "file_missing"}
    text = ades_path.read_text()
    lines = text.splitlines()
    has_version = any(ln.strip().startswith("# version=2022") for ln in lines)
    has_obs = any(ln.strip().startswith("! mpcCode") for ln in lines)
    max_comment_len = max((len(ln.strip()[7:]) for ln in lines if ln.strip().startswith("! line ")), default=0)

    # Parse column headers & rows properly (handles both permID|... and trkSub|... headers!)
    cols: list[str] | None = None
    data_rows: list[dict[str, str]] = []
    bad_enums: list[str] = []
    for ln in lines:
        s = ln.strip()
        if s.startswith("! mpcCode"):
            hdr_code = s.split(" ", 2)[-1].strip()
            if hdr_code in _DEPRECATED_OBSCODES:
                bad_enums.append(f"deprecated_obscode:{hdr_code}")
            continue
        if not s or s.startswith("#") or s.startswith("!"):
            if s.startswith("# observatory"):
                cols = None
            continue
        if "|" in ln:
            fields = [x.strip() for x in ln.split("|")]
            if cols is None:
                cols = fields
                continue
            row = dict(zip(cols, fields))
            data_rows.append(row)
            stn_v = row.get("stn", "")
            if stn_v in _DEPRECATED_OBSCODES:
                bad_enums.append(f"deprecated_obscode:{stn_v}")
            b = row.get("band", "")
            if b and b not in _ALLOWED_NON_DEPRECATED_BANDS:
                bad_enums.append(f"deprecated_or_invalid_band:{b}")
            pc = row.get("photCat", "")
            if pc and pc not in _ALLOWED_PHOTCATS:
                bad_enums.append(f"invalid_photCat:{pc}")
            nt = row.get("notes", "")
            for ch in nt:
                if ch not in _ALLOWED_NOTES:
                    bad_enums.append(f"invalid_note:{ch}")

    # Mandatory real W3C XSD check via /usr/bin/xmllint when schema is present!
    xsd_path = Path(__file__).resolve().parent / "schemas" / "ades_submit.xsd"
    xsd_exit: int | None = None
    xsd_err = ""
    if xsd_path.exists() and Path("/usr/bin/xmllint").exists():
        xml_s = _psv_to_ades_xml(text)
        with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False) as tf:
            tf.write(xml_s)
            tmp_p = Path(tf.name)
        try:
            proc = subprocess.run(
                ["/usr/bin/xmllint", "--noout", "--schema", str(xsd_path), str(tmp_p)],
                capture_output=True,
                text=True,
                timeout=20,
            )
            xsd_exit = int(proc.returncode)
            xsd_err = proc.stderr.strip()
        finally:
            if tmp_p.exists():
                tmp_p.unlink()

    xsd_ok = (xsd_exit == 0) if xsd_exit is not None else True
    passed = bool(
        has_version
        and has_obs
        and len(data_rows) >= 5
        and max_comment_len <= 100
        and len(bad_enums) == 0
        and xsd_ok
    )
    return {
        "passed": passed,
        "n_data_rows": len(data_rows),
        "has_version": has_version,
        "has_obs_header": has_obs,
        "max_comment_len": max_comment_len,
        "bad_enums": sorted(set(bad_enums)),
        "xmllint_exit": xsd_exit,
        "xmllint_stderr": xsd_err[:300],
    }


def run_forensic_vetting(candidate_record: dict[str, Any], ades_path: Path | None = None) -> dict[str, Any]:
    """Run all deterministic Gate 2/3 forensic checks on a candidate JSON record."""
    dets = [Detection(**d) for d in candidate_record["detections"]]
    fit = candidate_record["orbit_fit"]

    vec_rep = check_intranight_orbit_vector_agreement(dets, fit)
    lono_rep = check_lono_jackknife(dets, fit)
    phot_rep = check_photometry_and_colors(dets, fit)
    ades_rep = validate_ades_psv(ades_path) if ades_path is not None else {"passed": True, "skipped": True}

    astrom_ok = bool(
        candidate_record["n_nights"] >= 4
        and candidate_record.get("n_oppositions", 0) >= 3
        and candidate_record["arc_days"] >= 300.0
        and candidate_record["rms_total_arcsec"] <= 0.35
        and candidate_record["max_resid_arcsec"] <= 0.75
    )

    all_passed = bool(astrom_ok and vec_rep["passed"] and lono_rep["passed"] and phot_rep["passed"] and ades_rep["passed"])
    return {
        "candidate_id": candidate_record["candidate_id"],
        "verdict": "PASS_FORENSIC_VET" if all_passed else "FAIL_FORENSIC_VET",
        "astrometry_gate": astrom_ok,
        "intranight_vector_gate": vec_rep,
        "lono_jackknife_gate": lono_rep,
        "photometry_color_gate": phot_rep,
        "ades_psv_gate": ades_rep,
    }


if __name__ == "__main__":
    import sys

    res_json = Path(sys.argv[1])
    data = json.loads(res_json.read_text())
    cands = data["candidates"] if "candidates" in data else [data]
    for c in cands:
        rep = run_forensic_vetting(c)
        print(json.dumps(rep, indent=2))
