#!/usr/bin/env python3
"""Fast (~30s) offline Gold refit of LSDD004-LSDD007 on already-cached wide SODA cutouts
using the fixed-point _local_shift + 7-sigma Gaia DR3 quadratic plate model."""

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.time import Time

from solar_system.cfht_gold_vetter import promote_cfht_candidate_to_gold
from solar_system.orbit_math import (
    Detection,
    build_perturber_interpolator,
    fit_nbody_orbit_vaisala,
    observer_barycentric_au,
    predict_astrometry_nbody,
)

ASTRO = Path("/Users/lskarada/Lance/Research/Personal/astronomy")
RES = ASTRO / "results/solar_system/cfht_deep_hunt"


def run_lono(dets: list[Detection], r_init: float) -> dict:
    by_n: dict[int, list[Detection]] = {}
    for d in dets:
        by_n.setdefault(int(math.floor(d.mjd_utc)), []).append(d)
    nights = sorted(by_n.keys())
    mjds = [d.mjd_utc for d in dets]
    pert = build_perturber_interpolator(
        float(Time(min(mjds), format="mjd").tdb.jd) - 10.0,
        float(Time(max(mjds), format="mjd").tdb.jd) + 10.0,
    )
    folds = []
    for nk in nights:
        tr = [d for n, ds in by_n.items() if n != nk for d in ds]
        te = by_n[nk]
        f = fit_nbody_orbit_vaisala(tr, r_init_au=r_init, perturbers=pert)
        if not f.get("success"):
            folds.append({"night": nk, "median_err_as": None})
            continue
        tm = np.array([d.mjd_utc for d in te], dtype=float)
        ob, _ = observer_barycentric_au(tm, [d.obs_code for d in te])
        rp, dp, _ = predict_astrometry_nbody(np.array(f["state_bary_au_aud"]), float(f["jd_tdb_0"]), tm, ob, pert)
        errs = [
            math.hypot((((d.ra_deg - r) + 180.0) % 360.0 - 180.0) * math.cos(math.radians(d.dec_deg)) * 3600.0, (d.dec_deg - dc) * 3600.0)
            for d, r, dc in zip(te, rp.tolist(), dp.tolist())
        ]
        folds.append({"night": nk, "n_test": len(te), "median_err_as": round(float(np.median(errs)), 3), "max_err_as": round(float(np.max(errs)), 3)})
    interior = [x["median_err_as"] for x in folds[1:-1] if x.get("median_err_as") is not None]
    all_e = [x["median_err_as"] for x in folds if x.get("median_err_as") is not None]
    return {
        "n_nights": len(nights),
        "interior_median_as": round(float(np.median(interior)), 3) if interior else None,
        "interior_max_as": round(float(np.max(interior)), 3) if interior else None,
        "all_max_as": round(float(np.max(all_e)), 3) if all_e else None,
        "folds": folds,
    }


def main():
    manifest = json.loads((ASTRO / "data/solar_system/cfht_deep/ev_manifests/EV_CFHT_RA029_Decp170_2010_r_manifest.json").read_text())
    gaia_df = pd.read_parquet(ASTRO / "data/solar_system/cfht_deep/gaia_EV_CFHT_RA029_Decp170_2010_r.parquet")

    out = {}
    for tag, trk, wr, msnr in [
        ("C001", "LSDD004", 0.16, 4.5),
        ("C002", "LSDD005", 0.18, 5.0),
        ("C003", "LSDD006", 0.18, 5.0),
        ("C004", "LSDD007", 0.16, 4.8),
    ]:
        cid = f"EV_CFHT_RA029_Decp170_2010_r_{tag}"
        cdir = RES / cid
        cr = json.loads((cdir / "candidate_report.json").read_text())
        dets = [
            Detection(
                mjd_utc=float(d["mjd_utc"]),
                ra_deg=float(d["ra_deg"]),
                dec_deg=float(d["dec_deg"]),
                sigma_arcsec=0.05,
                obs_code="T14",
                mag=float(d["mag"]),
                band="r",
                exp_id=str(d.get("exp_id", "")),
                survey="CFHT_MegaPrime",
            )
            for d in cr["detections"]
        ]
        t0 = time.perf_counter()
        g = promote_cfht_candidate_to_gold(
            cid=cid,
            trk_sub=trk,
            seed_dets=dets,
            seed_fit=cr["orbit_fit"],
            manifest_rows=manifest,
            gaia_df=gaia_df,
            out_dir=cdir,
            min_diff_snr=msnr,
            max_resid_as=0.40,
            wide_rad_deg=wr,
        )
        obs = g["observations"]
        el_vr0 = g["orbit_bound_vr0"]["elements_helio"]
        final_dets = [
            Detection(
                mjd_utc=float(r["mjd_mid"]),
                ra_deg=float(r["ra_final"]),
                dec_deg=float(r["dec_final"]),
                sigma_arcsec=float(r["rms_ra"]),
                obs_code="T14",
                mag=float(r["mag_ab"]) if r.get("mag_ab") is not None else float("nan"),
                band=str(r.get("ades_band") or "Sr"),
                exp_id=str(r["obs_id"]),
                survey="CFHT_MegaPrime",
            )
            for r in obs
        ]
        lono = run_lono(final_dets, float(el_vr0["r_au"]))
        rec = {
            "trk_sub": trk,
            "candidate_id": cid,
            "n_exposures": g["n_exposures"],
            "n_nights": g["n_nights"],
            "arc_days": g["arc_days"],
            "rms_6dof_as": round(g["orbit_6dof"]["rms_total_arcsec"], 4),
            "rchi2_6dof": round(g["orbit_6dof"]["rchi2"], 3),
            "rms_vr0_as": round(g["orbit_bound_vr0"]["rms_total_arcsec"], 4),
            "max_vr0_as": round(g["orbit_bound_vr0"]["max_resid_arcsec"], 4),
            "rchi2_vr0": round(g["orbit_bound_vr0"]["rchi2"], 3),
            "r_au": round(el_vr0["r_au"], 3),
            "i_deg": round(el_vr0["i_deg"], 3),
            "a_vr0_au": round(el_vr0["a_au"], 3),
            "q_vr0_au": round(el_vr0["q_au"], 3),
            "e_vr0": round(el_vr0["e"], 4),
            "H_r": round(g["orbit_bound_vr0"]["H_mag_approx"], 2),
            "diam_km_p20_p04": [round(x, 1) for x in g["orbit_bound_vr0"]["diameter_km_range_p04_p20"]],
            "n_gaia_range": [min(o["n_gaia_poly"] for o in obs), max(o["n_gaia_poly"] for o in obs)],
            "poly_orders": sorted({o["gaia_poly_order"] for o in obs}),
            "n_with_ps1_mag": sum(o["mag_ab"] is not None for o in obs),
            "median_mag": round(float(np.median([o["mag_ab"] for o in obs if o["mag_ab"] is not None])), 2),
            "diff_snr_range": [round(min(o["snr_diff"] for o in obs), 1), round(max(o["snr_diff"] for o in obs), 1)],
            "lono": lono,
            "ades_xmllint": g["ades_validation"]["xmllint_exit"],
            "ades_passed": g["ades_validation"]["passed"],
            "ades_psv": g["ades_psv"],
            "diff_grid_png": g["diff_grid_png"],
        }
        out[trk] = rec
        print(
            f"{trk} ({time.perf_counter()-t0:.1f}s): {rec['n_exposures']}e/{rec['n_nights']}n arc={rec['arc_days']}d | "
            f"6dof={rec['rms_6dof_as']}\" vr0={rec['rms_vr0_as']}\" (rchi2={rec['rchi2_vr0']}, max={rec['max_vr0_as']}\") | "
            f"nG={rec['n_gaia_range']} ord={rec['poly_orders']} mag={rec['n_with_ps1_mag']}/{rec['n_exposures']} (med={rec['median_mag']}) | "
            f"LONO_int={lono['interior_median_as']}\" (max_all={lono['all_max_as']}\") | XSD={rec['ades_xmllint']}",
            flush=True,
        )

    (RES / "LSDD004_007_FINAL_OFFLINE_REFIT.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
