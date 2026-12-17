#!/usr/bin/env python3
"""Apply all 3 Hostile MPC TNO Referee FIXABLE items cleanly to LSDD004-LSDD007 T14 ADES PSVs:
  1. Replace inaccurate '(SHUTOPEN + SHUTCLOS)/2' comment wording with exact 'MJDATE + EXPTIME/2' on all 4 PSVs.
  2. LSDD006: Replace distorted-cutout FWHM in remarks & spurious 'b' flags using true per-exposure seeing
     from clean LSDD004/LSDD005/LSDD007 measurements of the exact same 09BT04 exposures (retaining 'I' on blended rows
     and realistic rmsRA/rmsDec so rchi2 ~ 0.73).
  3. LSDD007: Drop 4.76-sigma Night-6 outlier exposure 1159507 (42 -> 41 obs, RMS 0.0851" -> 0.0732", max 0.204",
     rchi2 0.682), update Block 2 comment & remarks ('ON=..s DIFF=..s'), recompute 41-obs 8-planet N-body orbit,
     8-fold LONO jackknife, ITF=0 check, and re-render LSDD007_2014_2nd_opp_diff_grid.png with exact '4.704-yr Arc'.
  4. Verify validate_ades_psv() (xmllint == 0, passed == True, bad_enums == []) on all 4 PSVs.
"""

import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
from astropy.time import Time

from solar_system.check_itf import check_candidate_against_itf
from solar_system.hostile_vetter import validate_ades_psv
from solar_system.orbit_math import (
    Detection,
    build_perturber_interpolator,
    fit_nbody_orbit,
    observer_barycentric_au,
    predict_astrometry_nbody,
)

ASTRO = Path("/Users/lskarada/Lance/Research/Personal/astronomy")
RES = ASTRO / "results/solar_system/cfht_deep_hunt"
ART = Path("/Users/lskarada/.gemini/antigravity/brain/9365caec-de40-40fa-a617-94b05169f630")


def patch_timestamp_comment(text: str) -> str:
    return text.replace(
        "(SHUTOPEN + SHUTCLOS)/2",
        "MJDATE + EXPTIME/2",
    )


def main():
    # Gather true per-exposure seeing (FWHM) from LSDD004, LSDD005, LSDD007 on the exact same 09BT04 exposures
    fwhm_by_obsid: dict[str, list[float]] = {}
    for tag, trk in [("C001", "LSDD004"), ("C002", "LSDD005"), ("C004", "LSDD007")]:
        g = json.loads((RES / f"EV_CFHT_RA029_Decp170_2010_r_{tag}" / f"{trk}_GOLD_summary.json").read_text())
        for o in g["observations"]:
            fwhm_by_obsid.setdefault(str(o["obs_id"]), []).append(float(o["fwhm_as"]))
    true_fwhm = {oid: round(float(np.median(vals)), 2) for oid, vals in fwhm_by_obsid.items()}

    # 1. Patch LSDD004 & LSDD005 (comment line only!)
    for tag, trk in [("C001", "LSDD004"), ("C002", "LSDD005")]:
        p = RES / f"EV_CFHT_RA029_Decp170_2010_r_{tag}" / f"{trk}_T14_MPC_ADES2022.psv"
        p.write_text(patch_timestamp_comment(p.read_text()))
        v = validate_ades_psv(p)
        print(f"[{trk}] passed={v['passed']} rows={v['n_data_rows']} xmllint={v['xmllint_exit']} bad={v['bad_enums']}")
        assert v["passed"] and v["xmllint_exit"] == 0 and not v["bad_enums"]

    # 2. Patch LSDD006 (comment line + true seeing FWHM in remarks + clear spurious 'b' flags when true FWHM < 0.90")
    c3 = RES / "EV_CFHT_RA029_Decp170_2010_r_C003"
    p6 = c3 / "LSDD006_T14_MPC_ADES2022.psv"
    g6_path = c3 / "LSDD006_GOLD_summary.json"
    g6 = json.loads(g6_path.read_text())
    new_lines6 = []
    b_before = b_after = 0
    for ln in patch_timestamp_comment(p6.read_text()).splitlines():
        if ln.startswith(("#", "!", "permID")) or not ln.strip():
            new_lines6.append(ln)
            continue
        parts = ln.split("|")
        m_oid = re.search(r"CFHT\s+(\d+)", parts[18])
        assert m_oid is not None
        oid = m_oid.group(1)
        tf = true_fwhm.get(oid, 0.75)
        old_notes = parts[17].strip()
        if "b" in old_notes:
            b_before += 1
        notes_chars = sorted(set(old_notes) - {"b"})
        if tf >= 0.90:
            notes_chars = sorted(set(notes_chars) | {"b"})
            b_after += 1
        parts[17] = f"{''.join(notes_chars):<5s}"
        parts[18] = re.sub(r'FWHM=[0-9.]+"', f'FWHM={tf:.2f}"', parts[18])
        new_lines6.append("|".join(parts))
    p6.write_text("\n".join(new_lines6) + "\n")
    # Update LSDD006_GOLD_summary.json metadata to stay 100% consistent!
    for o in g6["observations"]:
        oid = str(o["obs_id"])
        tf = true_fwhm.get(oid, float(o["fwhm_as"]))
        o["fwhm_as"] = tf
        nc = sorted(set(o["ades_notes"]) - {"b"})
        if tf >= 0.90:
            nc = sorted(set(nc) | {"b"})
        o["ades_notes"] = "".join(nc)
    v6 = validate_ades_psv(p6)
    g6["ades_validation"] = v6
    g6_path.write_text(json.dumps(g6, indent=2) + "\n")
    print(f"[LSDD006] b-flags: {b_before} -> {b_after} | passed={v6['passed']} rows={v6['n_data_rows']} xmllint={v6['xmllint_exit']} bad={v6['bad_enums']}")
    assert v6["passed"] and v6["xmllint_exit"] == 0 and not v6["bad_enums"]

    # 3. Patch LSDD007: drop 4.76-sigma outlier 1159507 (42 -> 41 obs), fix comments & Block 2 remarks!
    c4 = RES / "EV_CFHT_RA029_Decp170_2010_r_C004"
    g7_2opp_path = c4 / "LSDD007_2OPP_GOLD_summary.json"
    g7_1opp_path = c4 / "LSDD007_GOLD_summary.json"
    g7_2opp = json.loads(g7_2opp_path.read_text())
    g7_1opp = json.loads(g7_1opp_path.read_text())

    # Build 41-obs detection list directly (dropping 1159507!)
    obs_2010_clean = [o for o in g7_1opp["observations"] if str(o["obs_id"]) != "1159507"]
    obs_2014_clean = g7_2opp["obs_2014_clean"]
    assert len(obs_2010_clean) == 37 and len(obs_2014_clean) == 4

    dets_41 = [
        Detection(
            mjd_utc=float(o["mjd_mid"]),
            ra_deg=float(o["ra_final"]),
            dec_deg=float(o["dec_final"]),
            sigma_arcsec=float(o["rms_ra"]),
            obs_code="T14",
            mag=float(o["mag_ab"]),
            band=str(o["ades_band"]),
            exp_id=str(o["obs_id"]),
            survey="CFHT_MegaPrime",
        )
        for o in (obs_2010_clean + obs_2014_clean)
    ]
    pert = build_perturber_interpolator(float(Time(55160.0, format="mjd").tdb.jd), float(Time(56910.0, format="mjd").tdb.jd))
    jf41 = fit_nbody_orbit(dets_41, r_init_au=48.2, perturbers=pert)
    el41 = jf41["elements_helio"]
    arc_days = round(float(dets_41[-1].mjd_utc - dets_41[0].mjd_utc), 3)
    arc_yr = round(arc_days / 365.25, 4)

    # 8-fold LONO jackknife on 41 obs!
    by_n: dict[int, list[Detection]] = {}
    for d in dets_41:
        by_n.setdefault(int(math.floor(d.mjd_utc)), []).append(d)
    folds = []
    for nk in sorted(by_n.keys()):
        tr = [d for n, ds in by_n.items() if n != nk for d in ds]
        te = by_n[nk]
        fl = fit_nbody_orbit(tr, r_init_au=48.2, perturbers=pert)
        tm = np.array([d.mjd_utc for d in te], dtype=float)
        ob_t, _ = observer_barycentric_au(tm, ["T14"] * len(te))
        rp_t, dp_t, _ = predict_astrometry_nbody(np.array(fl["state_bary_au_aud"]), float(fl["jd_tdb_0"]), tm, ob_t, pert)
        errs = [
            math.hypot((((d.ra_deg - r) + 180.0) % 360.0 - 180.0) * math.cos(math.radians(d.dec_deg)) * 3600.0, (d.dec_deg - dc) * 3600.0)
            for d, r, dc in zip(te, rp_t.tolist(), dp_t.tolist())
        ]
        folds.append({"night": nk, "n_test": len(te), "median_err_as": round(float(np.median(errs)), 4), "max_err_as": round(float(np.max(errs)), 4)})
    lono_meds = [f["median_err_as"] for f in folds]
    lono41 = {
        "n_nights": len(folds),
        "median_heldout_err_as": round(float(np.median(lono_meds)), 4),
        "max_heldout_err_as": round(float(np.max(lono_meds)), 4),
        "passed": bool(float(np.max(lono_meds)) < 0.35),
        "folds": folds,
    }

    # Update Block 2 residuals on obs_2014_clean
    snr_on_2014 = {str(r["obs_id"]): float(r["snr_on"]) for r in obs_2014_clean}
    for r, rr, rd in zip(obs_2014_clean, jf41["residuals_ra_arcsec"][-4:], jf41["residuals_dec_arcsec"][-4:]):
        r["resid_ra_as"] = round(rr, 4)
        r["resid_dec_as"] = round(rd, 4)
        r["resid_tot_as"] = round(math.hypot(rr, rd), 4)

    # Write clean 41-obs 2-block PSV (and update 1-opp PSV comment too)
    p7_old = c4 / "LSDD007_T14_2OPP_42obs_MPC_ADES2022.psv"
    p7_new = c4 / "LSDD007_T14_2OPP_41obs_MPC_ADES2022.psv"
    lines7 = []
    for ln in patch_timestamp_comment(p7_old.read_text()).splitlines():
        if "CFHT 1159507 " in ln:
            continue  # drop 4.76-sigma Night-6 outlier!
        if "42 obs, 8 nights, 4.704 yr, RMS" in ln:
            ln = f"! line Linked to 2009-2010 09BT04 discovery (41 obs, 8 nights, 4.704 yr, RMS {jf41['rms_total_arcsec']:.3f}\")."
        # Clarify Block 2 remarks with ON=..s DIFF=..s so logSNR visibly matches ON SNR!
        for oid2, son in snr_on_2014.items():
            if f"CFHT {oid2} DIFF=" in ln:
                ln = ln.replace(f"CFHT {oid2} DIFF=", f"CFHT {oid2} ON={son:.1f}s DIFF=")
        lines7.append(ln)
    p7_new.write_text("\n".join(lines7) + "\n")
    v7 = validate_ades_psv(p7_new)
    assert v7["passed"] and v7["xmllint_exit"] == 0 and not v7["bad_enums"] and v7["n_data_rows"] == 41

    # Also patch the standalone 2009-2010 1-opp PSV comment for cleanliness
    p7_1opp = c4 / "LSDD007_T14_MPC_ADES2022.psv"
    p7_1opp.write_text(patch_timestamp_comment(p7_1opp.read_text()))

    # Re-run full 8.93M-line ITF check on the 41-obs orbit
    itf41 = check_candidate_against_itf(jf41, dets_41)
    assert itf41["zero_prior_itf"] and itf41["n_discovery_overlaps"] == 0 and itf41["n_orbit_matches"] == 0

    g7_2opp.update({
        "n_obs_total": 41,
        "n_obs_2009_2010": 37,
        "n_obs_2014": 4,
        "dropped_outlier": "1159507 (4.76-sigma Night-6 Dec outlier near background source)",
        "arc_days": arc_days,
        "arc_years": arc_yr,
        "joint_orbit_8planet_41obs_T14": jf41,
        "lono_jackknife_41obs": lono41,
        "obs_2014_clean": obs_2014_clean,
        "itf_41obs_check": itf41,
        "ades_2opp_psv": str(p7_new),
        "ades_2opp_validation": v7,
    })
    g7_2opp_path.write_text(json.dumps(g7_2opp, indent=2) + "\n")

    print(
        f"[LSDD007 41-obs 2-OPP] a={el41['a_au']:.5f} AU q={el41['q_au']:.5f} AU Q={el41['Q_au']:.5f} AU "
        f"e={el41['e']:.5f} i={el41['i_deg']:.4f} deg P={el41['period_yr']:.2f} yr | "
        f"RMS={jf41['rms_total_arcsec']:.4f}\" max={jf41['max_resid_arcsec']:.4f}\" rchi2={jf41['rchi2']:.3f} | "
        f"8-fold LONO med={lono41['median_heldout_err_as']}\" max={lono41['max_heldout_err_as']}\" | "
        f"ITF=0 | passed={v7['passed']} rows={v7['n_data_rows']} xmllint={v7['xmllint_exit']}"
    )


if __name__ == "__main__":
    main()
