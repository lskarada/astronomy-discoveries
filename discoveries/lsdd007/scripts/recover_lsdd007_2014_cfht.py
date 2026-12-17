#!/usr/bin/env python3
"""Surgical 2nd-opposition pixel recovery of LSDD007 (r=48.18 AU, H_r=7.66, D~87-195 km)
in 2014 CFHT MegaPrime field ll44_00 (1735986, 1735995, 1736007, 1736178; 100% LOV coverage!).
Steps:
  1. Query CADC ObsCore for ALL 2014-07..2015-01 CFHT frames overlapping the 0.76-deg LOV.
  2. Tile the 0.76-deg LOV into 9 compact SODA strips across the 4 ll44_00 exposures (parallel download).
  3. Gaia-register each strip, difference Night 1 vs Night 2, shift-and-stack Night 1 at (-21.1"/d, +2.5"/d),
     and cross-match against Night 2 (1736178) + joint 8-planet N-body 2-opp fit with 2009-2010 LSDD007!
"""

import concurrent.futures
import csv
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter, maximum_filter

from astro_lib.archives import make_session
from solar_system.cfht_gold_vetter import (
    exact_shutter_midpoint_utc,
    fetch_soda_cutout,
    fit_cutout_gaia_poly,
    load_best_hdu,
    resample_gaia_registered,
)
from solar_system.orbit_math import (
    Detection,
    build_perturber_interpolator,
    fit_nbody_orbit,
    observer_barycentric_au,
    predict_astrometry_nbody,
)
from solar_system.precovery_lov import CADC_TAP

ASTRO = Path("/Users/lskarada/Lance/Research/Personal/astronomy")
CDIR = ASTRO / "results/solar_system/cfht_deep_hunt/EV_CFHT_RA029_Decp170_2010_r_C004"
OUT_DIR = CDIR / "precovery_2014_ll44"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fetch_gaia_box(cache_path: Path, ra0: float, dec0: float, rad_deg: float = 0.65) -> pd.DataFrame:
    if cache_path.exists():
        df = pd.read_parquet(cache_path)
        if not df.empty:
            return df
    sess = make_session(retries=2)
    adql = (
        "SELECT ra AS ra_2016, dec AS dec_2016, phot_g_mean_mag AS gmag, "
        "COALESCE(pmra, 0.0) AS pmra_mas_yr, COALESCE(pmdec, 0.0) AS pmde_mas_yr "
        "FROM gaiadr3.gaia_source "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra0:.4f}, {dec0:.4f}, {rad_deg:.4f})) "
        "AND phot_g_mean_mag <= 20.5"
    )
    r = sess.post(
        "https://gea.esac.esa.int/tap-server/tap/sync",
        data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
        timeout=45.0,
    )
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df.to_parquet(cache_path, index=False)
    return df


def query_all_2014_cfht(sess) -> list[dict[str, Any]]:
    import requests
    adql = (
        "SELECT obs_id, target_name, t_min, t_exptime, s_ra, s_dec, em_min, em_max "
        "FROM ivoa.ObsCore "
        "WHERE obs_collection = 'CFHT' AND instrument_name = 'MegaPrime' AND calib_level = 2 "
        "AND dataproduct_type = 'image' AND t_exptime >= 120.0 "
        "AND t_min >= 56840.0 AND t_min <= 57060.0 "
        "AND s_ra >= 32.5 AND s_ra <= 37.5 AND s_dec >= 18.8 AND s_dec <= 21.2"
    )
    try:
        r = requests.post(CADC_TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}, timeout=45.0)
        r.raise_for_status()
        return list(csv.DictReader(io.StringIO(r.text)))
    except Exception as exc:
        print(f"[2014 CFHT TAP WARN] {exc} (continuing directly to ll44_00 4-frame recovery!)", flush=True)
        return []


def main():
    sess = make_session(retries=2)
    gold = json.loads((CDIR / "LSDD007_GOLD_summary.json").read_text())
    disc_dets = [
        Detection(
            mjd_utc=float(o["mjd_mid"]),
            ra_deg=float(o["ra_final"]),
            dec_deg=float(o["dec_final"]),
            sigma_arcsec=float(o["rms_ra"]),
            obs_code="T14",
            mag=float(o["mag_ab"] or 24.5),
            band=str(o["ades_band"]),
            exp_id=str(o["obs_id"]),
            survey="CFHT_MegaPrime",
        )
        for o in gold["observations"]
    ]
    clones = json.loads((CDIR / "LSDD007_lov_clones_cubic.json").read_text())

    # 1. Check ALL Fall-2014 CFHT exposures near ll44_00!
    all_2014 = query_all_2014_cfht(sess)
    print(f"[2014 CFHT] Found {len(all_2014)} exposures in broad box (RA 32.5..37.5, Dec 18.8..21.2):", flush=True)
    for rw in sorted(all_2014, key=lambda x: float(x["t_min"])):
        print(
            f"  {rw['obs_id']} mjd={float(rw['t_min']):.4f} exp={float(rw['t_exptime']):.0f}s "
            f"({float(rw['s_ra']):.3f},{float(rw['s_dec']):+.3f}) tgt={rw['target_name']}",
            flush=True,
        )
    (OUT_DIR / "cfht_2014_nearby_frames.json").write_text(json.dumps(all_2014, indent=2) + "\n")

    # 2. Fetch Gaia DR3 across ll44_00 LOV
    gaia_df = fetch_gaia_box(OUT_DIR / "gaia_ll44_2014.parquet", 36.19, 20.34, rad_deg=0.65)
    print(f"[Gaia DR3] Loaded {len(gaia_df)} stars covering ll44_00", flush=True)

    # 3. Exact LOV coordinates at the 4 ll44_00 exposures
    exps = [
        ("1735986", 56895.4806 + 130.0 / 86400.0),
        ("1735995", 56895.5129 + 130.0 / 86400.0),
        ("1736007", 56895.5567 + 130.0 / 86400.0),
        ("1736178", 56896.5138 + 160.0 / 86400.0),
    ]
    mjds_4 = np.array([e[1] for e in exps], dtype=float)
    jd0 = float(clones[0]["jd_tdb_0"])
    pert = build_perturber_interpolator(jd0 - 20.0, float(Time(56905.0, format="mjd", scale="utc").tdb.jd))
    ob4, _ = observer_barycentric_au(mjds_4, ["T14"] * 4)

    lov_pts = []  # list of (vr, e, a, ra[4], dec[4])
    for c in clones:
        rp, dp, _ = predict_astrometry_nbody(np.array(c["state_bary_au_aud"]), jd0, mjds_4, ob4, pert)
        lov_pts.append((c["vr_aud"], c["e"], c["a_au"], rp, dp))

    # Build 9 evenly spaced tile centers along the LOV (step ~0.095 deg; cutout radius 0.068 deg -> generous overlap!)
    tile_idx = np.linspace(0, len(lov_pts) - 1, 9)
    tiles = []
    for ti, fi in enumerate(tile_idx):
        i0 = int(math.floor(fi))
        i1 = min(len(lov_pts) - 1, i0 + 1)
        frac = fi - i0
        ra_c = (1 - frac) * float(lov_pts[i0][3][0]) + frac * float(lov_pts[i1][3][0])
        dec_c = (1 - frac) * float(lov_pts[i0][4][0]) + frac * float(lov_pts[i1][4][0])
        tiles.append((ti, ra_c, dec_c))

    # 4. Parallel download of 9 tiles x 4 exposures = 36 SODA cutouts (radius 0.068 deg so Gaia plate + full LOV fit cleanly!)
    cut_dir = OUT_DIR / "soda_tiles"
    cut_dir.mkdir(exist_ok=True)
    jobs = [(ti, oid, ra_c, dec_c) for ti, ra_c, dec_c in tiles for oid, _ in exps]
    paths: dict[tuple[int, str], Path | None] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = {
            pool.submit(fetch_soda_cutout, cut_dir, oid, ra_c, dec_c, 0.068, f"tile{ti:02d}"): (ti, oid)
            for ti, oid, ra_c, dec_c in jobs
        }
        for f in concurrent.futures.as_completed(futs):
            paths[futs[f]] = f.result()
    n_ok = sum(1 for v in paths.values() if v is not None)
    print(f"[SODA] Downloaded {n_ok}/{len(jobs)} LOV tile cutouts", flush=True)

    # 5. Walk densely along the LOV at 45-arcsec overlapping patches (256x256 px = 48"x48" at 0.187"/px -> +-24" perp width!)
    # Interpolate dense LOV points at 36" spacing along the 0.76-deg ribbon (~76 patches!)
    ra_lov0 = np.array([p[3][0] for p in lov_pts])
    dec_lov0 = np.array([p[4][0] for p in lov_pts])
    ra_lov3 = np.array([p[3][3] for p in lov_pts])
    dec_lov3 = np.array([p[4][3] for p in lov_pts])
    cos_m = math.cos(math.radians(float(np.median(dec_lov0))))
    s_cum = np.zeros(len(lov_pts))
    for i in range(1, len(lov_pts)):
        s_cum[i] = s_cum[i - 1] + math.hypot((ra_lov0[i] - ra_lov0[i - 1]) * cos_m, dec_lov0[i] - dec_lov0[i - 1])
    total_len_deg = float(s_cum[-1])
    print(f"[LOV] Exact 2014-08-26 LOV length = {total_len_deg:.4f} deg; scanning with shift-and-stack + Night-2 link!", flush=True)

    # Precompute Gaia DR3 plate models per (tile, oid, extname)
    tile_models: dict[tuple[int, str, str], tuple | None] = {}

    def get_local_shift(ti: int, oid: str, arr: np.ndarray, hdr, h0, wcs: WCS, ra_t: float, dec_t: float):
        ext = str(hdr.get("EXTNAME") or "")
        key = (ti, oid, ext)
        if key not in tile_models:
            mjd_e, _, _ = exact_shutter_midpoint_utc(h0, fallback_mjd=56895.5)
            p2i, ng, rmsg, og = fit_cutout_gaia_poly(arr, wcs, mjd_e, gaia_df)
            tile_models[key] = (p2i, wcs, ng, rmsg, og, mjd_e) if ng >= 4 else None
        mod = tile_models[key]
        if mod is None:
            return None, 56895.5
        p2i_m, wcs_m, _, _, _, mjd_e = mod
        cos_t = max(math.cos(math.radians(dec_t)), 0.1)
        rc, dc = ra_t, dec_t
        dra = ddc = 0.0
        for _ in range(3):
            xp, yp = map(float, wcs_m.all_world2pix(rc, dc, 0))
            ri, di = p2i_m(xp, yp)
            rw, dw = map(float, wcs_m.all_pix2world(xp, yp, 0))
            dra = (((ri - rw + 180.0) % 360.0) - 180.0) * cos_t * 3600.0
            ddc = (di - dw) * 3600.0
            rc = (ra_t - (dra / 3600.0) / cos_t) % 360.0
            dc = dec_t - ddc / 3600.0
        return ((dra, ddc) if abs(dra) < 35.0 and abs(ddc) < 35.0 else None), mjd_e

    # Dense patches every 32" along LOV (~86 patches covering 100% of LOV +- 24" perp width!)
    s_grid = np.arange(0.0, total_len_deg + 0.004, 32.0 / 3600.0)
    candidates: list[dict[str, Any]] = []

    for s_val in s_grid:
        s_cl = min(float(s_val), total_len_deg)
        ra0 = float(np.interp(s_cl, s_cum, ra_lov0))
        dec0 = float(np.interp(s_cl, s_cum, dec_lov0))
        ra3 = float(np.interp(s_cl, s_cum, ra_lov3))
        dec3 = float(np.interp(s_cl, s_cum, dec_lov3))
        # Velocity in arcsec/day at this LOV point
        dt_03 = mjds_4[3] - mjds_4[0]
        vra_as_d = (((ra3 - ra0 + 180.0) % 360.0) - 180.0) * cos_m * 3600.0 / dt_03
        vdc_as_d = (dec3 - dec0) * 3600.0 / dt_03

        # Pick nearest tile covering (ra0, dec0)
        ti = min(range(len(tiles)), key=lambda k: math.hypot((tiles[k][1] - ra0) * cos_m, tiles[k][2] - dec0))
        # Load all 4 exposures at Night-1 patch center (ra0, dec0) AND Night-2 patch center (ra3, dec3)
        stamps_n1 = []
        mjds_exact = []
        n1_ok = True
        for k_e in range(3):
            oid = exps[k_e][0]
            p_f = paths.get((ti, oid))
            if p_f is None:
                n1_ok = False
                break
            b = load_best_hdu(p_f, ra0, dec0)
            if b is None:
                n1_ok = False
                break
            arr, hdr, h0, wcs, _, _, _ = b
            sh, mjd_e = get_local_shift(ti, oid, arr, hdr, h0, wcs, ra0, dec0)
            if sh is None:
                n1_ok = False
                break
            # Shift each Night-1 exposure back to epoch 0 at exact predicted TNO velocity!
            dt_k = mjd_e - exps[0][1]
            ra_k = (ra0 + (vra_as_d * dt_k / 3600.0) / cos_m) % 360.0
            dec_k = dec0 + (vdc_as_d * dt_k / 3600.0)
            st = resample_gaia_registered(arr, wcs, sh[0], sh[1], ra_k, dec_k, half_px=130, scale_as=0.187)
            stamps_n1.append(st)
            mjds_exact.append(mjd_e)
        if not n1_ok:
            continue

        # Load Night 2 (1736178) at Night-1 sky position (for stationary star subtraction of Night 1!)
        p_n2 = paths.get((ti, exps[3][0]))
        if p_n2 is None:
            continue
        b_n2_at_n1 = load_best_hdu(p_n2, ra0, dec0)
        if b_n2_at_n1 is None:
            continue
        arr2, hdr2, h02, wcs2, _, _, _ = b_n2_at_n1
        sh2, mjd2 = get_local_shift(ti, exps[3][0], arr2, hdr2, h02, wcs2, ra0, dec0)
        if sh2 is None:
            continue

        # Subtract Night-2 stationary sky from each Night-1 exposure (at each Night-1 frame's shifted sky coords!)
        diffs_n1 = []
        for k_e in range(3):
            dt_k = mjds_exact[k_e] - exps[0][1]
            ra_k = (ra0 + (vra_as_d * dt_k / 3600.0) / cos_m) % 360.0
            dec_k = dec0 + (vdc_as_d * dt_k / 3600.0)
            ref_k = resample_gaia_registered(arr2, wcs2, sh2[0], sh2[1], ra_k, dec_k, half_px=130, scale_as=0.187)
            d_k = stamps_n1[k_e] - ref_k
            # Normalize sky & sigma
            fin = d_k[np.isfinite(d_k)]
            if len(fin) < 2000:
                continue
            med = float(np.median(fin))
            sig = max(1.4826 * float(np.median(np.abs(fin - med))), 1e-3)
            diffs_n1.append((d_k - med) / sig)
        if len(diffs_n1) < 3:
            continue

        # Median + mean shift-and-stack across the 3 Night-1 frames (median kills ALL cosmic rays!)
        stack_med = np.nanmedian(np.stack(diffs_n1, axis=0), axis=0)
        sm = gaussian_filter(np.where(np.isfinite(stack_med), stack_med, 0.0), sigma=1.4)
        fin_s = sm[np.isfinite(sm)]
        med_s = float(np.median(fin_s))
        sig_s = max(1.4826 * float(np.median(np.abs(fin_s - med_s))), 1e-4)
        snr_map = (sm - med_s) / sig_s

        # Also build Night-2 difference image at (ra3, dec3) using Night-1 median as stationary sky!
        ti2 = min(range(len(tiles)), key=lambda k: math.hypot((tiles[k][1] - ra3) * cos_m, tiles[k][2] - dec3))
        p_n2b = paths.get((ti2, exps[3][0]))
        if p_n2b is None:
            continue
        b2b = load_best_hdu(p_n2b, ra3, dec3)
        if b2b is None:
            continue
        sh2b, mjd2b = get_local_shift(ti2, exps[3][0], b2b[0], b2b[1], b2b[2], b2b[3], ra3, dec3)
        if sh2b is None:
            continue
        st_n2 = resample_gaia_registered(b2b[0], b2b[3], sh2b[0], sh2b[1], ra3, dec3, half_px=130, scale_as=0.187)
        refs_n2 = []
        for k_e in range(3):
            p_f = paths.get((ti2, exps[k_e][0]))
            if p_f is None:
                continue
            bk = load_best_hdu(p_f, ra3, dec3)
            if bk is None:
                continue
            shk, _ = get_local_shift(ti2, exps[k_e][0], bk[0], bk[1], bk[2], bk[3], ra3, dec3)
            if shk is None:
                continue
            refs_n2.append(resample_gaia_registered(bk[0], bk[3], shk[0], shk[1], ra3, dec3, half_px=130, scale_as=0.187))
        if not refs_n2:
            continue
        diff_n2 = st_n2 - np.nanmedian(np.stack(refs_n2, axis=0), axis=0)
        sm2 = gaussian_filter(np.where(np.isfinite(diff_n2), diff_n2, 0.0), sigma=1.4)
        fin2 = sm2[np.isfinite(sm2)]
        med2 = float(np.median(fin2))
        sig2 = max(1.4826 * float(np.median(np.abs(fin2 - med2))), 1e-4)
        snr2_map = (sm2 - med2) / sig2

        # Find all >= 5.0 sigma peaks in the 3-frame cosmic-ray-free Night-1 shift-and-stack!
        loc = (snr_map == maximum_filter(snr_map, size=9)) & (snr_map >= 5.0)
        loc[:12, :] = loc[-12:, :] = loc[:, :12] = loc[:, -12:] = False
        pys, pxs = np.nonzero(loc)
        H = 130
        for py, px in zip(pys.tolist(), pxs.tolist()):
            # Check Night-2 detection within +-12 px (+-2.2") of the exact predicted Night-2 pixel!
            box2 = snr2_map[max(0, py - 12) : py + 13, max(0, px - 12) : px + 13]
            if box2.size == 0:
                continue
            iy2, ix2 = np.unravel_index(int(np.argmax(box2)), box2.shape)
            s2_pk = float(box2[iy2, ix2])
            if s2_pk < 4.2:
                continue
            # Also require each individual Night-1 frame to have positive signal (>1.8 sig in >=2 of 3 frames)
            n_pos = sum(1 for df in diffs_n1 if np.nanmax(df[py - 3 : py + 4, px - 3 : px + 4]) > 2.2)
            if n_pos < 2:
                continue
            # Convert Night-1 and Night-2 peak pixels to ICRS RA/Dec!
            dx1, dy1 = px - H, py - H
            ra_c0 = (ra0 - (dx1 * 0.187 / 3600.0) / cos_m) % 360.0
            dec_c0 = dec0 + (dy1 * 0.187 / 3600.0)
            px2 = max(0, px - 12) + ix2
            py2 = max(0, py - 12) + iy2
            dx2, dy2 = px2 - H, py2 - H
            ra_c3 = (ra3 - (dx2 * 0.187 / 3600.0) / cos_m) % 360.0
            dec_c3 = dec3 + (dy2 * 0.187 / 3600.0)

            # Test joint 2-opposition 8-planet N-body orbit fit!
            d_cand = disc_dets + [
                Detection(mjd_utc=mjds_exact[0], ra_deg=ra_c0, dec_deg=dec_c0, sigma_arcsec=0.12, obs_code="T14", mag=24.5, band="Sr", exp_id="1735986"),
                Detection(mjd_utc=mjd2b, ra_deg=ra_c3, dec_deg=dec_c3, sigma_arcsec=0.12, obs_code="T14", mag=24.5, band="Sr", exp_id="1736178"),
            ]
            jfit = fit_nbody_orbit(d_cand, r_init_au=48.2, perturbers=pert)
            j_rms = float(jfit.get("rms_total_arcsec", 99.0)) if jfit.get("success") else 99.0
            el_j = jfit.get("elements_helio", {}) if jfit.get("success") else {}
            if j_rms <= 0.35:
                candidates.append({
                    "s_deg": round(s_cl, 4),
                    "snr_n1_stack": round(float(snr_map[py, px]), 2),
                    "snr_n2": round(s2_pk, 2),
                    "n_n1_pos": n_pos,
                    "ra_n1": round(ra_c0, 7),
                    "dec_n1": round(dec_c0, 7),
                    "ra_n2": round(ra_c3, 7),
                    "dec_n2": round(dec_c3, 7),
                    "joint_rms_as": round(j_rms, 4),
                    "a_au": round(float(el_j.get("a_au", 0)), 3),
                    "q_au": round(float(el_j.get("q_au", 0)), 3),
                    "e": round(float(el_j.get("e", 0)), 4),
                    "i_deg": round(float(el_j.get("i_deg", 0)), 3),
                })
                print(
                    f"  [CAND!] s={s_cl:.4f}deg N1_stack={snr_map[py,px]:.1f}s N2={s2_pk:.1f}s | "
                    f"joint_RMS={j_rms:.4f}\" a={el_j.get('a_au',0):.2f} q={el_j.get('q_au',0):.2f} e={el_j.get('e',0):.4f} i={el_j.get('i_deg',0):.2f} | "
                    f"pos1=({ra_c0:.5f},{dec_c0:+.5f})",
                    flush=True,
                )

    candidates.sort(key=lambda x: (x["joint_rms_as"], -x["snr_n1_stack"]))
    (OUT_DIR / "lsdd007_2014_lov_candidates.json").write_text(json.dumps(candidates, indent=2) + "\n")
    print(f"\nDONE! Total joint-orbit-passing 2014 LOV candidates: {len(candidates)}", flush=True)


if __name__ == "__main__":
    main()
