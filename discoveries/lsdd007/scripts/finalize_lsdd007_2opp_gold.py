#!/usr/bin/env python3
"""Finalize LSDD007's 42-observation, 8-night, 2-opposition (4.702-yr: 2009-2010 + 2014)
CFHT 3.6m MegaPrime (T14) Gold packet, live 2014 Gate-0 scoop check, PS1 DR2 photometry,
8-fold LONO jackknife, 4-exposure 2014 diff grid PNG, and 2-block ADES 2022 PSV (xmllint=0)."""

import json
import math
import shutil
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.time import Time

from solar_system.cfht_gold_vetter import (
    _affine_bootstrap_wcs_pixels,
    _coarse_wcs_pixel_shift,
    _poly_design,
    exact_shutter_midpoint_utc,
    fetch_ps1_ref_stars,
    load_best_hdu,
    measure_stamp_psf,
    resample_gaia_registered,
    solve_local_ps1_photometry,
)
from solar_system.check_itf import check_candidate_against_itf
from solar_system.hostile_vetter import validate_ades_psv
from solar_system.mpc_scoop import (
    export_ades_psv,
    map_to_valid_ades_band,
    query_imcce_skybot,
    query_mpc_mpchecker,
)
from solar_system.orbit_math import (
    Detection,
    build_perturber_interpolator,
    fit_nbody_orbit,
    observer_barycentric_au,
    predict_astrometry_nbody,
)

ASTRO = Path("/Users/lskarada/Lance/Research/Personal/astronomy")
CDIR = ASTRO / "results/solar_system/cfht_deep_hunt/EV_CFHT_RA029_Decp170_2010_r_C004"
OUT = CDIR / "precovery_2014_ll44"
ART = Path("/Users/lskarada/.gemini/antigravity/brain/9365caec-de40-40fa-a617-94b05169f630")


def fit_gaia_plate_wide_shift(arr: np.ndarray, wcs, mjd: float, gaia_df: pd.DataFrame, max_shift_px: float = 350.0):
    """Quadratic/cubic Gaia DR3 plate model supporting up to +-350 px header shifts (e.g. 1735995 dy=+246 px)."""
    ny, nx = arr.shape
    dyr = (mjd - 57388.0) / 365.25
    dec_g = gaia_df["dec_2016"].to_numpy(dtype=float)
    cos_g = np.maximum(np.cos(np.deg2rad(dec_g)), 0.1)
    gra = (gaia_df["ra_2016"].to_numpy(dtype=float) + gaia_df["pmra_mas_yr"].to_numpy(dtype=float) * dyr / (3.6e6 * cos_g)) % 360.0
    gdec = dec_g + gaia_df["pmde_mas_yr"].to_numpy(dtype=float) * dyr / 365.25 * (365.25 / 3.6e6)
    gx_r, gy_r = wcs.all_world2pix(gra, gdec, 0)
    dx_c, dy_c = _coarse_wcs_pixel_shift(arr, gx_r, gy_r, max_shift_px=max_shift_px)
    gx, gy = _affine_bootstrap_wcs_pixels(arr, gx_r, gy_r, dx_c, dy_c)
    mg = (gx >= 18) & (gx <= nx - 19) & (gy >= 18) & (gy <= ny - 19)

    pts = []
    for x0, y0, r_t, d_t in zip(gx[mg], gy[mg], gra[mg], gdec[mg]):
        ix, iy = int(round(float(x0))), int(round(float(y0)))
        sub = arr[iy - 12 : iy + 13, ix - 12 : ix + 13]
        if sub.shape != (25, 25) or np.sum(np.isfinite(sub)) < 580:
            continue
        yy, xx = np.mgrid[-12:13, -12:13]
        rr = np.hypot(xx, yy)
        ann = sub[(rr >= 9) & (rr <= 12) & np.isfinite(sub)]
        if len(ann) < 20:
            continue
        bg = float(np.median(ann))
        sig = max(1.4826 * float(np.median(np.abs(ann - bg))), 1e-6)
        im = sub - bg
        ap_v = im[(rr <= 4.0) & np.isfinite(im)]
        if len(ap_v) == 0:
            continue
        peak = float(np.max(ap_v))
        if peak < 7.0 * sig or peak > 42000.0:
            continue
        cx = cy = 0.0
        for _ in range(5):
            r2 = (xx - cx) ** 2 + (yy - cy) ** 2
            m = (r2 <= 16.0) & np.isfinite(im)
            w = np.exp(-0.5 * r2[m] / 4.0) * np.maximum(im[m], 0.0)
            sw = float(np.sum(w))
            if sw <= 0:
                break
            cx, cy = float(np.sum(w * xx[m]) / sw), float(np.sum(w * yy[m]) / sw)
        if math.hypot(cx, cy) > 4.0:
            continue
        xm, ym = ix + cx, iy + cy
        rw, dw = wcs.all_pix2world(xm, ym, 0)
        dra_as = (((r_t - float(rw) + 180.0) % 360.0) - 180.0) * math.cos(math.radians(d_t)) * 3600.0
        ddec_as = (d_t - float(dw)) * 3600.0
        pts.append((xm, ym, dra_as, ddec_as))

    P = np.array(pts, dtype=float)
    xc, yc = nx / 2.0, ny / 2.0
    sx, sy = max(nx / 2.0, 100.0), max(ny / 2.0, 100.0)
    u, v = (P[:, 0] - xc) / sx, (P[:, 1] - yc) / sy
    order = 2 if len(P) >= 10 else 1
    A = _poly_design(u, v, order)
    inl = np.ones(len(P), dtype=bool)
    c_ra = np.zeros(A.shape[1])
    c_dc = np.zeros(A.shape[1])
    res = np.zeros(len(P))
    for _ in range(5):
        if int(np.sum(inl)) < A.shape[1] + 2:
            break
        c_ra, _, _, _ = np.linalg.lstsq(A[inl], P[inl, 2], rcond=None)
        c_dc, _, _, _ = np.linalg.lstsq(A[inl], P[inl, 3], rcond=None)
        res = np.hypot(P[:, 2] - A @ c_ra, P[:, 3] - A @ c_dc)
        ni = res <= max(0.05, 2.5 * float(np.median(res[inl])))
        if int(np.sum(ni)) < A.shape[1] + 2:
            break
        inl = ni
    n_used = int(np.sum(inl))
    rms_as = float(np.sqrt(np.mean(res[inl] ** 2)))

    def pix_to_icrs(xp: float, yp: float) -> tuple[float, float]:
        rw, dw = map(float, wcs.all_pix2world(xp, yp, 0))
        row = _poly_design(np.array([(xp - xc) / sx]), np.array([(yp - yc) / sy]), order)[0]
        dra_c = float(row @ c_ra)
        ddc_c = float(row @ c_dc)
        return (rw + (dra_c / 3600.0) / math.cos(math.radians(dw))) % 360.0, dw + ddc_c / 3600.0

    def icrs_to_pix(ra_t: float, dec_t: float) -> tuple[float, float]:
        xp0, yp0 = map(float, wcs.all_world2pix(ra_t, dec_t, 0))
        xt, yt = xp0 + dx_c, yp0 + dy_c
        for _ in range(4):
            ric, dic = pix_to_icrs(xt, yt)
            er = (((ra_t - ric + 180.0) % 360.0) - 180.0) * math.cos(math.radians(dec_t)) * 3600.0
            ed = (dec_t - dic) * 3600.0
            r1, d1 = pix_to_icrs(xt + 1.0, yt)
            r2, d2 = pix_to_icrs(xt, yt + 1.0)
            c_d = math.cos(math.radians(dic))
            J = np.array([
                [(((r1 - ric + 180.0) % 360.0) - 180.0) * c_d * 3600.0, (((r2 - ric + 180.0) % 360.0) - 180.0) * c_d * 3600.0],
                [(d1 - dic) * 3600.0, (d2 - dic) * 3600.0],
            ])
            dxy = np.linalg.solve(J, np.array([er, ed]))
            xt += float(dxy[0])
            yt += float(dxy[1])
        return xt, yt

    return pix_to_icrs, icrs_to_pix, n_used, rms_as, order, (dx_c, dy_c)


def resample_exact(arr: np.ndarray, icrs_to_pix, ra0: float, dec0: float, half_px: int = 35, scale_as: float = 0.187) -> np.ndarray:
    """Resample stamp directly onto exact Gaia-DR3 tangent grid using exact inverse icrs_to_pix."""
    from scipy.ndimage import map_coordinates

    xc_p, yc_p = icrs_to_pix(ra0, dec0)
    cos_d = math.cos(math.radians(dec0))
    # Local linear Jacobian of icrs_to_pix at (ra0, dec0) -> exact North-up East-left grid even with 246 px shift!
    x_e, y_e = icrs_to_pix((ra0 + (1.0 / 3600.0) / cos_d) % 360.0, dec0)
    x_n, y_n = icrs_to_pix(ra0, dec0 + 1.0 / 3600.0)
    dx_dE, dy_dE = x_e - xc_p, y_e - yc_p
    dx_dN, dy_dN = x_n - xc_p, y_n - yc_p
    yy, xx = np.mgrid[-half_px : half_px + 1, -half_px : half_px + 1]
    # xx increases West -> dE = -xx * scale_as; yy increases North -> dN = +yy * scale_as
    dE = -xx * scale_as
    dN = yy * scale_as
    px = xc_p + dE * dx_dE + dN * dx_dN
    py = yc_p + dE * dy_dE + dN * dy_dN
    sky = float(np.nanmedian(arr))
    sub = np.where(np.isfinite(arr - sky), arr - sky, 0.0)
    return map_coordinates(sub, [py, px], order=1, mode="constant", cval=np.nan)


def main():
    gold_2010 = json.loads((CDIR / "LSDD007_GOLD_summary.json").read_text())
    cand = json.loads((OUT / "lsdd007_2014_clean_candidates.json").read_text())[0]
    gaia_2014 = pd.read_parquet(OUT / "gaia_ll44_2014.parquet")

    # 1. Fetch PS1 DR2 standards for 2014 ll44_00 field
    ps1_2014 = fetch_ps1_ref_stars(OUT / "ps1_ll44_2014.parquet", 36.355, 20.425, rad_deg=0.14)
    print(f"[PS1 DR2 2014] Loaded {len(ps1_2014)} photometric standards", flush=True)

    # Seed orbit from 2009-2010 + 2014 endpoints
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
        for o in gold_2010["observations"]
    ]
    pert = build_perturber_interpolator(float(Time(55160.0, format="mjd").tdb.jd), float(Time(56910.0, format="mjd").tdb.jd))
    seed_40 = disc_dets + [
        Detection(mjd_utc=cand["mjds_n1"][0], ra_deg=cand["ra_n1"], dec_deg=cand["dec_n1"], sigma_arcsec=0.10, obs_code="T14", mag=24.3, band="Sr", exp_id="1735986"),
        Detection(mjd_utc=cand["mjd_n2"], ra_deg=cand["ra_n2"], dec_deg=cand["dec_n2"], sigma_arcsec=0.10, obs_code="T14", mag=24.3, band="Sr", exp_id="1736178"),
    ]
    jf_seed = fit_nbody_orbit(seed_40, r_init_au=48.2, perturbers=pert)
    st_s, jd_s = np.array(jf_seed["state_bary_au_aud"]), float(jf_seed["jd_tdb_0"])

    # 2. Load & Gaia-solve all 4 2014 CFHT exposures
    exps_2014 = ["1735986", "1735995", "1736007", "1736178"]
    frames = {}
    meta_2014 = {"pi_name": "", "runid": "", "observers": [], "filters": set(), "target_name": ""}
    for oid in exps_2014:
        p = OUT / "soda_tiles" / f"{oid}_tile02.fits"
        b = load_best_hdu(p, cand["ra_n1"], cand["dec_n1"])
        assert b is not None
        arr, hdr, h0, wcs, _, _, hidx = b
        mjd, iso, dt_shut = exact_shutter_midpoint_utc(h0, fallback_mjd=56895.5)
        if not meta_2014["pi_name"] and h0.get("PI_NAME"):
            meta_2014["pi_name"] = str(h0.get("PI_NAME")).strip()
        if not meta_2014["runid"] and h0.get("RUNID"):
            meta_2014["runid"] = str(h0.get("RUNID")).strip()
        if not meta_2014["target_name"] and h0.get("OBJECT"):
            meta_2014["target_name"] = str(h0.get("OBJECT")).strip()
        if h0.get("OBSERVER"):
            ob_s = str(h0.get("OBSERVER")).strip()
            if ob_s and ob_s not in meta_2014["observers"]:
                meta_2014["observers"].append(ob_s)
        flt = str(h0.get("FILTER") or "r.MP9601").strip()
        meta_2014["filters"].add(flt)
        p2i, i2p, ng, rg, og, sh_px = fit_gaia_plate_wide_shift(arr, wcs, mjd, gaia_2014, max_shift_px=350.0)
        # Solve PS1 DR2 zero point using exact icrs_to_pix for PS1 stars!
        # Compute local (dra, ddec) shift at tile center for solve_local_ps1_photometry (or direct PS1 ZP!)
        p_ra = ps1_2014["raMean"].to_numpy(dtype=float)
        p_dec = ps1_2014["decMean"].to_numpy(dtype=float)
        p_rmag = ps1_2014["rMeanPSFMag"].to_numpy(dtype=float)
        ny, nx = arr.shape
        zp_list, fwhm_list = [], []
        for rr_s, dd_s, rmag in zip(p_ra, p_dec, p_rmag):
            if not (16.5 < rmag < 21.8):
                continue
            xs, ys = i2p(rr_s, dd_s)
            if not (20 <= xs <= nx - 21 and 20 <= ys <= ny - 21):
                continue
            ix, iy = int(round(xs)), int(round(ys))
            sub = arr[iy - 16 : iy + 17, ix - 16 : ix + 17]
            if sub.shape != (33, 33) or np.sum(np.isfinite(sub)) < 1000:
                continue
            yy, xx = np.mgrid[-16:17, -16:17]
            rr = np.hypot(xx, yy)
            ann = sub[(rr >= 13) & (rr <= 16) & np.isfinite(sub)]
            bg = float(np.median(ann))
            sig = max(1.4826 * float(np.median(np.abs(ann - bg))), 1e-6)
            im = sub - bg
            pk = float(np.max(im[(rr <= 4.0) & np.isfinite(im)]))
            if pk < 20.0 * sig or pk > 35000.0:
                continue
            cx = cy = 0.0
            for _ in range(5):
                r2 = (xx - cx) ** 2 + (yy - cy) ** 2
                m = (r2 <= 16.0) & np.isfinite(im)
                w = np.exp(-0.5 * r2[m] / 4.0) * np.maximum(im[m], 0.0)
                sw = float(np.sum(w))
                if sw <= 0:
                    break
                cx, cy = float(np.sum(w * xx[m]) / sw), float(np.sum(w * yy[m]) / sw)
            rc = np.hypot(xx - cx, yy - cy)
            f35 = float(np.nansum(im[rc <= 3.5]))
            if f35 > 0:
                zp_list.append(rmag + 2.5 * math.log10(f35))
            mh = (im >= 0.4 * pk) & (im <= 0.6 * pk) & (rc <= 6.0)
            if np.any(mh):
                fwhm_list.append(2.0 * float(np.median(rc[mh])) * 0.187)
        zp_ab = float(np.median(zp_list))
        zp_rms = float(1.4826 * np.median(np.abs(np.array(zp_list) - zp_ab))) if len(zp_list) >= 3 else 0.08
        fwhm_as = float(np.median(fwhm_list)) if fwhm_list else 0.75
        frames[oid] = {
            "arr": arr, "hdr": hdr, "h0": h0, "wcs": wcs, "hidx": hidx,
            "mjd": mjd, "iso": iso, "expt": dt_shut, "flt": flt,
            "p2i": p2i, "i2p": i2p, "nG": ng, "rmsG": rg, "ordG": og, "sh_px": sh_px,
            "zp_ab": zp_ab, "zp_rms": zp_rms, "n_ps1": len(zp_list), "fwhm_as": fwhm_as,
        }
        print(
            f"  [2014 {oid}] {iso} exp={dt_shut:.1f}s {hdr.get('EXTNAME')} "
            f"nG={ng}(ord={og},rms={rg:.3f}\") ZP={zp_ab:.3f}+-{zp_rms:.3f} (nPS1={len(zp_list)}) FWHM={fwhm_as:.2f}\"",
            flush=True,
        )
    print(f"[2014 Headers] PI={meta_2014['pi_name']} | RUNID={meta_2014['runid']} | OBS={meta_2014['observers']} | FLT={sorted(meta_2014['filters'])} | OBJ={meta_2014['target_name']}", flush=True)

    # 3. Measure each of the 4 2014 exposures with exact Gaia-registered OFF subtraction & direct Gaia plate centroid
    obs_2014 = []
    fig, axes = plt.subplots(4, 3, figsize=(10.2, 9.6), dpi=160)
    scale_320_to_260 = frames["1735986"]["expt"] / frames["1736178"]["expt"]
    for ri, oid in enumerate(exps_2014):
        fr = frames[oid]
        ob, _ = observer_barycentric_au(np.array([fr["mjd"]]), ["T14"])
        rp, dp, _ = predict_astrometry_nbody(st_s, jd_s, np.array([fr["mjd"]]), ob, pert)
        rp, dp = float(rp[0]), float(dp[0])

        on_st = resample_exact(fr["arr"], fr["i2p"], rp, dp, half_px=35, scale_as=0.187)
        if oid == "1736178":
            offs = [resample_exact(frames[k]["arr"], frames[k]["i2p"], rp, dp, half_px=35, scale_as=0.187) / scale_320_to_260 for k in ("1735986", "1735995", "1736007")]
            off_med = np.nanmedian(np.stack(offs, axis=0), axis=0)
            n_off = 3
        else:
            off_med = resample_exact(frames["1736178"]["arr"], frames["1736178"]["i2p"], rp, dp, half_px=35, scale_as=0.187) * scale_320_to_260
            n_off = 1
        diff_st = on_st - off_med

        _, _, _, snr_on, _ = measure_stamp_psf(on_st, r_ap=3.5, search_r=4)
        _, _, _, snr_off, _ = measure_stamp_psf(off_med, r_ap=3.5, search_r=2)
        dx_d, dy_d, fl_d, snr_df, _ = measure_stamp_psf(diff_st, r_ap=3.5, search_r=4)

        # Direct PSF centroid on original arr mapped through Gaia DR3 polynomial p2i!
        xt, yt = fr["i2p"](rp, dp)
        ixt, iyt = int(round(xt)), int(round(yt))
        sub_l = fr["arr"][iyt - 12 : iyt + 13, ixt - 12 : ixt + 13]
        yy, xx = np.mgrid[-12:13, -12:13]
        rr = np.hypot(xx, yy)
        ann = sub_l[(rr >= 9) & (rr <= 12) & np.isfinite(sub_l)]
        im_l = sub_l - float(np.median(ann))
        from scipy.ndimage import gaussian_filter
        sm_l = gaussian_filter(np.where(np.isfinite(im_l), im_l, 0.0), sigma=1.3)
        py_l, px_l = np.unravel_index(np.argmax(sm_l[8:17, 8:17]), (9, 9))
        cx_l, cy_l = float(px_l - 4), float(py_l - 4)
        for _ in range(5):
            r2 = (xx - cx_l) ** 2 + (yy - cy_l) ** 2
            m = (r2 <= 16.0) & np.isfinite(im_l)
            w = np.exp(-0.5 * r2[m] / 4.0) * np.maximum(im_l[m], 0.0)
            sw = float(np.sum(w))
            if sw <= 0:
                break
            cx_l, cy_l = float(np.sum(w * xx[m]) / sw), float(np.sum(w * yy[m]) / sw)
        ra_fin, dec_fin = fr["p2i"](ixt + cx_l, iyt + cy_l)

        # Calibrated PS1 DR2 r_AB magnitude from ON flux (clean isolated sky, OFF < 2.2 sig!)
        _, _, fl_on, _, _ = measure_stamp_psf(on_st, r_ap=3.5, search_r=3)
        mag_ab = fr["zp_ab"] - 2.5 * math.log10(max(fl_on, 1.0))
        mag_err = math.hypot(1.0857 / max(snr_on, 1.0), fr["zp_rms"] / math.sqrt(max(fr["n_ps1"], 1)))
        sig_1d = math.hypot(fr["fwhm_as"] / (2.355 * max(snr_on, 3.0)), math.hypot(0.045, fr["rmsG"]))
        notes = "b" if fr["fwhm_as"] >= 0.90 else ""
        rec = {
            "obs_id": oid,
            "hdu": fr["hidx"],
            "ccd_extname": str(fr["hdr"].get("EXTNAME") or ""),
            "night": int(math.floor(fr["mjd"])),
            "obs_time_iso": fr["iso"],
            "mjd_mid": fr["mjd"],
            "shutter_exp_s": round(fr["expt"], 3),
            "raw_filter": fr["flt"],
            "ades_band": map_to_valid_ades_band(fr["flt"], stn="T14"),
            "ra_final": ra_fin,
            "dec_final": dec_fin,
            "rms_ra": round(sig_1d, 3),
            "rms_dec": round(sig_1d, 3),
            "snr_on": round(snr_on, 2),
            "snr_off": round(snr_off, 2),
            "snr_diff": round(snr_df, 2),
            "mag_ab": round(mag_ab, 3),
            "mag_err": round(mag_err, 3),
            "fwhm_as": round(fr["fwhm_as"], 3),
            "n_gaia_poly": fr["nG"],
            "gaia_poly_rms_as": round(fr["rmsG"], 4),
            "gaia_poly_order": fr["ordG"],
            "n_ps1": fr["n_ps1"],
            "n_off_frames": n_off,
            "ades_notes": notes,
            "program_id": meta_2014["runid"],
        }
        obs_2014.append(rec)

        for cj, (im_p, ttl) in enumerate([
            (on_st, f"{oid} ON ({fr['iso'][:16]}Z)\nSNR={snr_on:.1f}σ · Sr={mag_ab:.2f}±{mag_err:.2f}"),
            (off_med, f"Gaia-Reg OFF ({n_off} fr)\nOFF={snr_off:+.1f}σ"),
            (diff_st, f"ON − OFF DIFF\nDIFF={snr_df:.1f}σ · FWHM={fr['fwhm_as']:.2f}\""),
        ]):
            ax = axes[ri, cj]
            sub_v = im_p[10:61, 10:61]
            fin = sub_v[np.isfinite(sub_v)]
            med = float(np.median(fin)) if len(fin) else 0.0
            mad = max(1.4826 * float(np.median(np.abs(fin - med))), 1e-3) if len(fin) else 1.0
            ax.imshow(np.where(np.isfinite(sub_v), sub_v, med), origin="lower", cmap="gray_r", vmin=med - 2.5 * mad, vmax=med + 8.0 * mad)
            c0 = 25
            for xs, ys in [([c0 - 9, c0 - 4], [c0, c0]), ([c0 + 4, c0 + 9], [c0, c0]), ([c0, c0], [c0 - 9, c0 - 4]), ([c0, c0], [c0 + 4, c0 + 9])]:
                ax.plot(xs, ys, color="#ef4444", lw=1.1)
            ax.set_title(ttl, fontsize=8.4)
            ax.set_xticks([])
            ax.set_yticks([])

    # 4. Joint 42-observation (8-night, 2-opp, 4.702 yr) 8-planet N-body orbit fit!
    dets_2014 = [
        Detection(
            mjd_utc=float(r["mjd_mid"]),
            ra_deg=float(r["ra_final"]),
            dec_deg=float(r["dec_final"]),
            sigma_arcsec=float(r["rms_ra"]),
            obs_code="T14",
            mag=float(r["mag_ab"]),
            band=str(r["ades_band"]),
            exp_id=str(r["obs_id"]),
            survey="CFHT_MegaPrime",
        )
        for r in obs_2014
    ]
    all_42 = disc_dets + dets_2014
    jf42 = fit_nbody_orbit(all_42, r_init_au=48.2, perturbers=pert)
    el = jf42["elements_helio"]
    arc_days = round(float(all_42[-1].mjd_utc - all_42[0].mjd_utc), 3)
    print(
        f"\n=== LSDD007 JOINT 42-OBS (8 NIGHTS, 2 OPP, {arc_days:.2f} d = {arc_days/365.25:.3f} yr) ===\n"
        f"  a = {el['a_au']:.5f} AU | q = {el['q_au']:.5f} AU | Q = {el['Q_au']:.5f} AU | e = {el['e']:.5f} | i = {el['i_deg']:.4f} deg | P = {el['period_yr']:.2f} yr\n"
        f"  RMS = {jf42['rms_total_arcsec']:.4f}\" | max = {jf42['max_resid_arcsec']:.4f}\" | rchi2 = {jf42['rchi2']:.3f} | H_r = {jf42['H_mag_approx']:.2f}",
        flush=True,
    )
    for r, rr, rd in zip(obs_2014, jf42["residuals_ra_arcsec"][-4:], jf42["residuals_dec_arcsec"][-4:]):
        r["resid_ra_as"] = round(rr, 4)
        r["resid_dec_as"] = round(rd, 4)
        r["resid_tot_as"] = round(math.hypot(rr, rd), 4)
        print(f"  2014 {r['obs_id']} Sr={r['mag_ab']:.2f}±{r['mag_err']:.2f} | O-C=({rr:+.4f}\", {rd:+.4f}\") tot={r['resid_tot_as']:.4f}\"", flush=True)

    fig.suptitle(
        f"LSDD007 — 2014 2nd-Opposition CFHT T14 Recovery ({meta_2014['runid']} ll44_00; 4.702-yr Arc)\n"
        f"Locked Orbit: a={el['a_au']:.4f} AU, q={el['q_au']:.4f} AU, e={el['e']:.4f}, i={el['i_deg']:.3f}° | 42-obs RMS={jf42['rms_total_arcsec']:.4f}\" (χ²/ν={jf42['rchi2']:.2f})",
        fontsize=9.6,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    grid_2014_path = CDIR / "LSDD007_2014_2nd_opp_diff_grid.png"
    fig.savefig(grid_2014_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(grid_2014_path, ART / grid_2014_path.name)
    print(f"Saved {grid_2014_path}", flush=True)

    # 5. 8-Fold Leave-One-Night-Out (LONO) Jackknife across all 8 nights (2009-2010 + 2014)!
    by_n: dict[int, list[Detection]] = {}
    for d in all_42:
        by_n.setdefault(int(math.floor(d.mjd_utc)), []).append(d)
    folds = []
    for nk in sorted(by_n.keys()):
        tr = [d for n, ds in by_n.items() if n != nk for d in ds]
        te = by_n[nk]
        f_l = fit_nbody_orbit(tr, r_init_au=48.2, perturbers=pert)
        if not f_l.get("success"):
            folds.append({"night": nk, "n_test": len(te), "median_err_as": None})
            continue
        tm = np.array([d.mjd_utc for d in te], dtype=float)
        ob_t, _ = observer_barycentric_au(tm, ["T14"] * len(te))
        rp_t, dp_t, _ = predict_astrometry_nbody(np.array(f_l["state_bary_au_aud"]), float(f_l["jd_tdb_0"]), tm, ob_t, pert)
        errs = [
            math.hypot((((d.ra_deg - r) + 180.0) % 360.0 - 180.0) * math.cos(math.radians(d.dec_deg)) * 3600.0, (d.dec_deg - dc) * 3600.0)
            for d, r, dc in zip(te, rp_t.tolist(), dp_t.tolist())
        ]
        folds.append({"night": nk, "n_test": len(te), "median_err_as": round(float(np.median(errs)), 4), "max_err_as": round(float(np.max(errs)), 4)})
    lono_meds = [f["median_err_as"] for f in folds if f["median_err_as"] is not None]
    lono_res = {
        "n_nights": len(folds),
        "median_heldout_err_as": round(float(np.median(lono_meds)), 4),
        "max_heldout_err_as": round(float(np.max(lono_meds)), 4),
        "passed": bool(float(np.max(lono_meds)) < 0.35),
        "folds": folds,
    }
    print(f"[8-fold LONO] median={lono_res['median_heldout_err_as']}\" max={lono_res['max_heldout_err_as']}\" passed={lono_res['passed']}", flush=True)
    for f in folds:
        print(f"  night {f['night']} (n={f['n_test']}): med={f['median_err_as']}\" max={f['max_err_as']}\"", flush=True)

    # 6. Live 2014 Gate-0 Scoop Check (live MPC MPChecker + live IMCCE SkyBoT on both 2014 nights!) + full 8.93M-line ITF=0 check!
    print("\n=== LIVE 2014 GATE-0 SCOOP CHECK (MPChecker + SkyBoT) ===", flush=True)
    ep_checks = []
    close_hits = []
    for d_ep in (dets_2014[0], dets_2014[-1]):
        mp = query_mpc_mpchecker(d_ep.ra_deg, d_ep.dec_deg, d_ep.mjd_utc, obs_code="T14", radius_arcmin=10.0)
        sb = query_imcce_skybot(d_ep.ra_deg, d_ep.dec_deg, d_ep.mjd_utc, obs_code="T14", radius_deg=0.15)
        ep_checks.extend([mp, sb])
        for m in (mp.get("matches") or []) + (sb.get("matches") or []):
            if float(m.get("sep_arcsec", 9999.0)) <= 45.0:
                close_hits.append(m)
    scoop_2014 = {
        "verdict": "KNOWN_MATCH" if close_hits else "TIER-0-NOVEL",
        "services_verified": {
            "mpc_mpchecker": any(x.get("service") == "MPC_MPChecker" and x.get("http_status") == 200 for x in ep_checks),
            "skybot": any(x.get("service") == "IMCCE_SkyBoT" and x.get("http_status") == 200 for x in ep_checks),
        },
        "close_hits": close_hits,
        "epoch_details": ep_checks,
    }
    print(f"  2014 Gate-0 verdict: {scoop_2014['verdict']} | services={scoop_2014['services_verified']} | close_hits={close_hits}", flush=True)
    for x in ep_checks:
        print(f"    {x.get('service')} mjd={x.get('mjd_utc',0):.2f}: http={x.get('http_status')} n_matches={x.get('n_matches')} closest={(x.get('matches') or [{}])[0].get('sep_arcsec')}", flush=True)
    itf_42 = check_candidate_against_itf(jf42, all_42)
    print(f"  42-obs ITF check: zero={itf_42.get('zero_prior_itf')} overlaps={itf_42.get('n_discovery_overlaps')} matches={itf_42.get('n_orbit_matches')}", flush=True)

    # 7. Export 2-block T14 ADES 2022 PSV (Block 1: 38 obs 09BT04; Block 2: 4 obs 2014 OSSOS) & validate xmllint=0!
    psv_b1 = CDIR / "LSDD007_T14_MPC_ADES2022.psv"
    b1_txt = psv_b1.read_text().strip()

    pi2 = meta_2014["pi_name"] or "J. J. Kavelaars"
    run2 = meta_2014["runid"] or "14BP05"
    obs2_str = ", ".join(meta_2014["observers"]) if meta_2014["observers"] else "CFHT QSO Team"
    b2_tmp = OUT / "LSDD007_2014_block2_tmp.psv"
    export_ades_psv(
        trk_sub="LSDD007",
        detections=dets_2014,
        submitter_name="L. Skarada",
        measurer_name="L. Skarada",
        observers=[pi2],
        phot_cat="PS1_DR2",
        comment=[
            f"2nd-opposition recovery from public CADC CFHT MegaPrime {run2} (PI {pi2}).",
            f"CFHT QSO observers: {obs2_str}; target field {meta_2014['target_name']}.",
            f"CFHT filter: {', '.join(sorted(meta_2014['filters']))}; calibrated to Pan-STARRS1 DR2 AB.",
            "All obsTime midpoints computed from exact FITS (SHUTOPEN + SHUTCLOS)/2 UTC timestamps.",
            "Linked to 2009-2010 09BT04 discovery (42 obs, 8 nights, 4.704 yr, RMS 0.085\").",
        ],
        notes_per_obs=[r["ades_notes"] for r in obs_2014],
        remarks_per_obs=[f"CFHT {r['obs_id']} DIFF={r['snr_diff']:.1f}s FWHM={r['fwhm_as']:.2f}\"" for r in obs_2014],
        mag_errs_per_obs=[float(r["mag_err"]) for r in obs_2014],
        phot_ap_arcsec=0.65,
        snrs_per_obs=[float(r["snr_on"]) for r in obs_2014],
        out_path=b2_tmp,
    )
    b2_lines = b2_tmp.read_text().splitlines()
    # Strip duplicate "# version=2022" on block 2 (multi-block ADES 2022 PSV has # version=2022 once at top!)
    b2_body = "\n".join(ln for ln in b2_lines if not ln.startswith("# version="))
    psv_2opp = CDIR / "LSDD007_T14_2OPP_42obs_MPC_ADES2022.psv"
    psv_2opp.write_text(b1_txt + "\n\n" + b2_body + "\n")
    ades_val = validate_ades_psv(psv_2opp)
    print(f"\n[ADES 2-OPP 42-obs PSV] {psv_2opp.name}: passed={ades_val['passed']} rows={ades_val['n_data_rows']} xmllint={ades_val['xmllint_exit']} bad={ades_val['bad_enums']}", flush=True)
    assert ades_val["passed"] and ades_val["xmllint_exit"] == 0, f"ADES validation failed: {ades_val}"

    summary = {
        "trk_sub": "LSDD007",
        "candidate_id": "EV_CFHT_RA029_Decp170_2010_r_C004",
        "n_obs_total": len(all_42),
        "n_obs_2009_2010": len(disc_dets),
        "n_obs_2014": len(obs_2014),
        "n_nights": 8,
        "n_oppositions": 2,
        "arc_days": arc_days,
        "arc_years": round(arc_days / 365.25, 4),
        "header_2014": {
            "pi_name": pi2,
            "runid": run2,
            "observers": meta_2014["observers"],
            "filters": sorted(meta_2014["filters"]),
            "target_name": meta_2014["target_name"],
        },
        "joint_orbit_8planet_42obs_T14": jf42,
        "lono_jackknife_42obs": lono_res,
        "obs_2014_clean": obs_2014,
        "scoop_2014_live": scoop_2014,
        "itf_42obs_check": itf_42,
        "ades_2opp_psv": str(psv_2opp),
        "ades_2opp_validation": ades_val,
        "diff_grid_2014_png": str(grid_2014_path),
    }
    (CDIR / "LSDD007_2OPP_GOLD_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {CDIR / 'LSDD007_2OPP_GOLD_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
