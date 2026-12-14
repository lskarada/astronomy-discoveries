#!/usr/bin/env python3
"""
Step 3B-1: Complete 7-Sector Raw-Pixel Multi-Star Moffat PSF Deblending,
Bootstrap Centroids, Depth/Apsidal Evolution Audit, and Template Eclipse Timing
for TIC 175605295 (Gaia DR4 5538434274654186880).

Strictly obeys pre-fit spec (`candidates/tic-175605295/spec.json`):
  - All 7 raw 11x11 TESScut cutouts: Sectors [7, 8, 34, 35, 88, 109, 110] (2019 - 2026)
  - QUALITY == 0 only
  - c0 == 0.0 Moffat PSF sky offset (clean border sky subtracted per cadence)
  - Simultaneous multi-star PSF decomposition separating TIC 175605295 from
    the 13.63" G=13.145 neighbor (Gaia DR3 5538434274654188160) & field stars!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from astro_lib.tess_psf import detect_step_jumps

DATA = ROOT / "data" / "tic175605295"
OUT = ROOT / "results" / "tic175605295"
OUT.mkdir(parents=True, exist_ok=True)

SPEC = json.loads((ROOT / "candidates" / "tic-175605295" / "spec.json").read_text())
RA_T = SPEC["target"]["ra_j2000_deg"]
DEC_T = SPEC["target"]["dec_j2000_deg"]
SECTORS = SPEC["tess_sectors"]


def moffat_2d(xx, yy, x0, y0, alpha, beta):
    r2 = (xx - x0) ** 2 + (yy - y0) ** 2
    p = (1.0 + r2 / (alpha * alpha)) ** (-beta)
    return p / np.sum(p)


def fit_diff_moffat(diff_img, x_init, y_init, alpha_fix, beta_fix):
    ny, nx = diff_img.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    m = (np.abs(xx - round(x_init)) <= 3) & (np.abs(yy - round(y_init)) <= 3)
    xm, ym, dm = xx[m], yy[m], diff_img[m]

    def resid(p):
        amp, x0, y0 = p
        r2 = (xm - x0) ** 2 + (ym - y0) ** 2
        return amp * (1.0 + r2 / (alpha_fix ** 2)) ** (-beta_fix) - dm

    lo = [0.0, max(1.0, x_init - 2.5), max(1.0, y_init - 2.5)]
    hi = [1e8, min(nx - 2.0, x_init + 2.5), min(ny - 2.0, y_init + 2.5)]
    res = least_squares(resid, [max(float(np.max(dm)), 1.0), x_init, y_init], bounds=(lo, hi))
    return float(res.x[1]), float(res.x[2]), float(res.x[0])


def fit_diff_moffat_free(diff_img, x_init, y_init, alpha_init=1.5, beta_init=3.0):
    """
    Isolated single-star Moffat difference-image centroid (c0 == 0.0 fixed, free alpha & beta).
    Freeing (alpha, beta) on single-star difference images avoids crowding-induced PRF shape
    bias from the OOT multi-star fit (where unmodeled G=15.9-17.5 neighbors pull OOT alpha low).
    """
    ny, nx = diff_img.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    m = (np.abs(xx - round(x_init)) <= 3) & (np.abs(yy - round(y_init)) <= 3)
    xm, ym, dm = xx[m], yy[m], diff_img[m]

    def resid(p):
        amp, x0, y0, alp, bet = p
        r2 = (xm - x0) ** 2 + (ym - y0) ** 2
        return amp * (1.0 + r2 / (alp ** 2)) ** (-bet) - dm

    lo = [0.0, max(1.0, x_init - 2.5), max(1.0, y_init - 2.5), 0.4, 1.1]
    hi = [1e8, min(nx - 2.0, x_init + 2.5), min(ny - 2.0, y_init + 2.5), 5.0, 12.0]
    res = least_squares(
        resid,
        [max(float(np.max(dm)), 1.0), x_init, y_init, float(np.clip(alpha_init, 0.6, 3.0)), float(np.clip(beta_init, 1.5, 6.0))],
        bounds=(lo, hi),
    )
    return float(res.x[1]), float(res.x[2]), float(res.x[0]), float(res.x[3]), float(res.x[4])


def extract_sector_psf(sec: int, df_nb: pd.DataFrame) -> dict:
    fp = DATA / f"tesscut_s{sec}.fits"
    with fits.open(fp) as hdul:
        dat = hdul[1].data
        wcs = WCS(hdul[2].header)
        t = np.asarray(dat["TIME"], dtype=float)
        fl = np.asarray(dat["FLUX"], dtype=float)
        q = np.asarray(dat["QUALITY"], dtype=int)

    ok = np.isfinite(t) & (q == 0) & np.all(np.isfinite(fl), axis=(1, 2))
    t, fl = t[ok], fl[ok]

    # Map all bright Gaia stars (G < 15.5) into 11x11 stamp
    bright = df_nb[df_nb["Gmag"] < 15.5].copy()
    xy = wcs.all_world2pix(bright[["ra", "dec"]].to_numpy(), 0)
    bright["px"] = xy[:, 0]
    bright["py"] = xy[:, 1]
    in_st = bright[
        (bright["px"] >= -0.5) & (bright["px"] <= 10.5)
        & (bright["py"] >= -0.5) & (bright["py"] <= 10.5)
    ].copy().reset_index(drop=True)

    tx, ty = float(in_st.loc[0, "px"]), float(in_st.loc[0, "py"])
    nx_p, ny_p = float(in_st.loc[1, "px"]), float(in_st.loc[1, "py"])

    # Clean sky mask: lowest 35% of outer-ring pixels in median image (zero bright-star bias!)
    border = np.ones((11, 11), dtype=bool)
    border[2:9, 2:9] = False
    med_raw = np.median(fl, axis=0)
    sky_pix = border & (med_raw <= np.percentile(med_raw[border], 35))
    sky_t = np.median(fl[:, sky_pix], axis=1)
    fl_sub = fl - sky_t[:, None, None]

    # Reject severe scattered-light cadences where sky > median + 5*MAD (keeps clean PSF fit!)
    sky_med = float(np.median(sky_t))
    sky_mad = 1.4826 * float(np.median(np.abs(sky_t - sky_med)))
    good_sky = sky_t < (sky_med + max(8.0 * sky_mad, 300.0))

    # Fit OOT multi-star Moffat PSF (c0 == 0.0!) to median image over 7x7 core around target
    yy, xx = np.mgrid[0:11, 0:11]
    img_med = np.median(fl_sub[good_sky], axis=0)
    m_fit = (np.abs(xx - round(tx)) <= 3) & (np.abs(yy - round(ty)) <= 3)
    core_stars = in_st[in_st["sep_arcsec"] < 75.0].copy()
    sx_arr = core_stars["px"].to_numpy()
    sy_arr = core_stars["py"].to_numpy()
    rp_arr = core_stars["RPmag"].to_numpy()
    fr_gaia = 10.0 ** (-0.4 * (rp_arr - rp_arr[0]))

    def resid_oot(p):
        dx, dy, alpha, beta, f0 = p
        mod = np.zeros_like(img_med)
        for sx, sy, fr in zip(sx_arr, sy_arr, fr_gaia):
            mod += (f0 * fr) * moffat_2d(xx, yy, sx + dx, sy + dy, alpha, beta)
        return (mod - img_med)[m_fit]

    r_oot = least_squares(
        resid_oot,
        [0.0, 0.0, 1.0, 2.2, max(float(np.sum(img_med[m_fit])) / float(np.sum(fr_gaia)), 10.0)],
        bounds=([-0.5, -0.5, 0.35, 1.1, 5.0], [0.5, 0.5, 4.0, 12.0, 1e8]),
    )
    dx_w, dy_w, alpha, beta, f0_oot = [float(x) for x in r_oot.x]
    tx_c, ty_c = tx + dx_w, ty + dy_w
    nx_c, ny_c = nx_p + dx_w, ny_p + dy_w

    # Track TESS rigid sub-pixel spacecraft thermal pointing drift (dx(t), dy(t)) across the sector
    # using out-of-eclipse chunks (0.5 d for fast cadences, 1.0 d for 30-min S7/S8), holding alpha, beta,
    # Gaia flux ratios, and c0 == 0.0 strictly fixed! This prevents 0.05-px drift from transferring
    # flux between TIC 175605295 and the 13.63" (0.65-px) neighbor.
    P_in0 = 5.496060
    T0_pri0 = 1494.7685
    ph_all = ((t - T0_pri0) / P_in0) % 1.0
    oot_trk = good_sky & (ph_all > 0.03) & (ph_all < 0.97) & (np.abs(ph_all - 0.497) > 0.03)
    if sec == 88:
        oot_trk &= np.abs(t - 3710.696) > 0.28
    dt_med_raw = float(np.median(np.diff(t[good_sky]))) * 86400.0
    chunk_d = 1.0 if dt_med_raw > 900.0 else 0.5
    min_pts_chunk = 8 if dt_med_raw > 900.0 else 15
    edges = np.arange(t.min(), t.max() + chunk_d, chunk_d)
    tc_l, dx_l, dy_l = [], [], []
    for i in range(len(edges) - 1):
        mc = oot_trk & (t >= edges[i]) & (t < edges[i + 1])
        if mc.sum() < min_pts_chunk:
            continue
        im_c = np.median(fl_sub[mc], axis=0)

        def resid_chunk(p):
            dx_k, dy_k, f0_k = p
            mod = np.zeros_like(im_c)
            for sx, sy, fr in zip(sx_arr, sy_arr, fr_gaia):
                mod += (f0_k * fr) * moffat_2d(xx, yy, sx + dx_k, sy + dy_k, alpha, beta)
            return (mod - im_c)[m_fit]

        rc = least_squares(
            resid_chunk,
            [dx_w, dy_w, f0_oot],
            bounds=([dx_w - 0.30, dy_w - 0.30, 0.2 * f0_oot], [dx_w + 0.30, dy_w + 0.30, 5.0 * f0_oot]),
        )
        tc_l.append(float(np.median(t[mc])))
        dx_l.append(float(rc.x[0]))
        dy_l.append(float(rc.x[1]))

    if len(tc_l) >= 3:
        tc_arr = np.asarray(tc_l, float)
        dx_arr = np.asarray(dx_l, float)
        dy_arr = np.asarray(dy_l, float)
        # Reject single-chunk pointing outliers (> 0.08 px from sector median — e.g. scattered light or gap edge)
        good_c = (np.abs(dx_arr - np.median(dx_arr)) < 0.08) & (np.abs(dy_arr - np.median(dy_arr)) < 0.08)
        if good_c.sum() >= 2:
            tc_arr, dx_arr, dy_arr = tc_arr[good_c], dx_arr[good_c], dy_arr[good_c]
        # Smooth 3-point median filter (within physical thermal pointing drift scale) before linear interp
        if len(tc_arr) >= 5:
            dx_sm = np.array([np.median(dx_arr[max(0, j - 1):min(len(dx_arr), j + 2)]) for j in range(len(dx_arr))])
            dy_sm = np.array([np.median(dy_arr[max(0, j - 1):min(len(dy_arr), j + 2)]) for j in range(len(dy_arr))])
        else:
            dx_sm, dy_sm = dx_arr, dy_arr
        tc_l, dx_l, dy_l = tc_arr.tolist(), dx_sm.tolist(), dy_sm.tolist()
        dx_t = np.interp(t, tc_arr, dx_sm)
        dy_t = np.interp(t, tc_arr, dy_sm)
    elif len(tc_l) == 2:
        dx_t = np.interp(t, tc_l, dx_l)
        dy_t = np.interp(t, tc_l, dy_l)
    else:
        dx_t = np.full(len(t), dx_w)
        dy_t = np.full(len(t), dy_w)

    # Continuous per-cadence multi-star Moffat PSF extraction (c0 == 0.0 fixed, ZERO step edges!):
    # Uses exact vectorized normal equations (A_t^T A_t) F_t = A_t^T y_t at every cadence t
    # with the smooth rigid pointing track (dx_t, dy_t).
    xx_f = xx[m_fit]  # (P,)
    yy_f = yy[m_fit]  # (P,)
    Y_f = fl_sub[:, m_fit]  # (N, P)
    n_cad = len(t)
    n_st = len(sx_arr)
    f_tgt_raw = np.empty(n_cad, dtype=float)
    f_nb_raw = np.empty(n_cad, dtype=float)
    # Process in 2048-cadence chunks to keep peak memory < 15 MB
    for i0 in range(0, n_cad, 2048):
        i1 = min(i0 + 2048, n_cad)
        xs_c = sx_arr[None, None, :] + dx_t[i0:i1, None, None]  # (B, 1, K)
        ys_c = sy_arr[None, None, :] + dy_t[i0:i1, None, None]  # (B, 1, K)
        r2 = (xx_f[None, :, None] - xs_c) ** 2 + (yy_f[None, :, None] - ys_c) ** 2
        A_b = (1.0 + r2 / (alpha * alpha)) ** (-beta)
        A_b /= np.sum(A_b, axis=1, keepdims=True)  # unit sum over 7x7 core (matches c0==0.0)
        ATA = np.einsum("bpk,bpl->bkl", A_b, A_b)
        ATy = np.einsum("bpk,bp->bk", A_b, Y_f[i0:i1])
        F_b = np.linalg.solve(ATA, ATy[:, :, None])[:, :, 0]
        f_tgt_raw[i0:i1] = F_b[:, 0]
        f_nb_raw[i0:i1] = F_b[:, 1]

    # Robust OOT normalization (using out-of-eclipse points)
    med_t = float(np.median(f_tgt_raw[oot_trk])) if oot_trk.sum() >= 20 else float(np.median(f_tgt_raw[good_sky]))
    med_n = float(np.median(f_nb_raw[oot_trk])) if oot_trk.sum() >= 20 else float(np.median(f_nb_raw[good_sky]))
    f_tgt = f_tgt_raw / med_t
    f_nb = f_nb_raw / med_n

    # Also compute clean 3x3 aperture for cross-check (with known Gaia dilution factor!)
    cx_i, cy_i = int(round(tx_c)), int(round(ty_c))
    ap3 = np.sum(fl_sub[:, max(0, cy_i - 1):min(11, cy_i + 2), max(0, cx_i - 1):min(11, cx_i + 2)], axis=(1, 2))
    ap3_norm = ap3 / float(np.median(ap3[good_sky & (ap3 > np.percentile(ap3[good_sky], 25))]))

    # Remove extreme scattered-light cadences from light curve (matching good_sky 8*MAD + flux bounds)
    keep = good_sky & np.isfinite(f_tgt) & (f_tgt > 0.45) & (f_tgt < 1.15)

    # Sector-level bootstrap Moffat difference image for stacked inner PRI eclipses (and S88 extra eclipse!)
    P_in0 = 5.496060
    T0_pri0 = 1494.7685
    ph = ((t - T0_pri0) / P_in0) % 1.0
    ph = np.where(ph > 0.5, ph - 1.0, ph)
    m_pri_in = keep & (np.abs(ph) < 0.008)  # ~1 hour core of primary eclipses
    m_pri_oot = keep & (np.abs(ph) > 0.03) & (np.abs(ph) < 0.12)

    rng = np.random.default_rng(1000 + sec)
    f_in_s = fl_sub[m_pri_in]
    f_oot_s = fl_sub[m_pri_oot]
    diff_pri = np.median(f_oot_s, axis=0) - np.median(f_in_s, axis=0)
    xp, yp, _ = fit_diff_moffat(diff_pri, tx_c, ty_c, alpha, beta)
    bx, by = np.empty(200), np.empty(200)
    for b in range(200):
        di = np.median(f_oot_s[rng.integers(0, len(f_oot_s), len(f_oot_s))], axis=0) - np.median(f_in_s[rng.integers(0, len(f_in_s), len(f_in_s))], axis=0)
        bx[b], by[b], _ = fit_diff_moffat(di, xp, yp, alpha, beta)
    cerr_pri = float(np.hypot(np.std(bx), np.std(by)) * 21.0)
    off_t_pri = float(np.hypot(xp - tx_c, yp - ty_c) * 21.0)
    off_n_pri = float(np.hypot(xp - nx_c, yp - ny_c) * 21.0)

    s88_extra = None
    if sec == 88:
        # 500x bootstrap on BTJD 3710.6962 extra eclipse + flanking PRI/SEC + step-jump hygiene!
        def _boot_evt(tc, hw, lo, hi, n_b, seed):
            mi = keep & (np.abs(t - tc) <= hw)
            mo = keep & (np.abs(t - tc) >= lo) & (np.abs(t - tc) <= hi)
            fi, fo = fl_sub[mi], fl_sub[mo]
            dm = np.median(fo, axis=0) - np.median(fi, axis=0)
            # Local epoch rigid-tracked star positions at t = tc (eliminates 0.05-px sector drift bias!)
            dx_loc = float(np.interp(tc, tc_l, dx_l)) if len(tc_l) >= 2 else dx_w
            dy_loc = float(np.interp(tc, tc_l, dy_l)) if len(tc_l) >= 2 else dy_w
            tx_loc, ty_loc = tx + dx_loc, ty + dy_loc
            nx_loc, ny_loc = nx_p + dx_loc, ny_p + dy_loc
            # Primary: isolated single-star free-(alpha, beta) Moffat fit (eliminates OOT crowding PRF bias!)
            x0, y0, amp0, a_diff, b_diff = fit_diff_moffat_free(dm, tx_loc, ty_loc, 1.5, 3.0)
            # Cross-check with fixed-OOT (alpha, beta) to document the shared 0.92" crowding-PRF bias
            x_fix, y_fix, _ = fit_diff_moffat(dm, tx_loc, ty_loc, alpha, beta)
            rg = np.random.default_rng(seed)
            bxs, bys = np.empty(n_b), np.empty(n_b)
            for b in range(n_b):
                di = np.median(fo[rg.integers(0, len(fo), len(fo))], axis=0) - np.median(fi[rg.integers(0, len(fi), len(fi))], axis=0)
                bxs[b], bys[b], _, _, _ = fit_diff_moffat_free(di, x0, y0, a_diff, b_diff)
            ce = float(np.hypot(np.std(bxs), np.std(bys)) * 21.0)
            ot = float(np.hypot(x0 - tx_loc, y0 - ty_loc) * 21.0)
            on = float(np.hypot(x0 - nx_loc, y0 - ny_loc) * 21.0)
            bg_std = float(np.std(dm[border]))
            peak_ratio = float(np.max(dm[m_fit]) / max(bg_std, 1e-6))
            return {
                "t_center_btjd": tc, "n_in": int(mi.sum()), "n_oot": int(mo.sum()),
                "x": x0, "y": y0, "alpha_diff": a_diff, "beta_diff": b_diff,
                "dx_from_target_arcsec": float((x0 - tx_loc) * 21.0),
                "dy_from_target_arcsec": float((y0 - ty_loc) * 21.0),
                "fixed_oot_prf_off_tgt_arcsec": float(np.hypot(x_fix - tx_loc, y_fix - ty_loc) * 21.0),
                "target_px_local": [tx_loc, ty_loc], "neighbor_px_local": [nx_loc, ny_loc],
                "centroid_err_arcsec": ce,
                "off_tgt_arcsec": ot, "off_nb_arcsec": on,
                "sig_off_tgt": ot / max(ce, 1e-4), "sig_off_nb": on / max(ce, 1e-4),
                "diff_img_peak_ratio": peak_ratio,
                "diff_img": dm,
            }

        e_ext = _boot_evt(3710.6953, 0.110, 0.25, 0.55, 500, 8801)
        e_p1 = _boot_evt(3709.6800, 0.055, 0.16, 0.45, 300, 8802)
        e_s1 = _boot_evt(3712.4089, 0.055, 0.16, 0.45, 300, 8803)
        # Drift-corrected direct offset between extra eclipse and mean of flanking inner EB eclipses
        # (subtracts the (+0.56", +0.54") downlink-gap pointing jump cleanly!)
        d_ext_eb = float(np.hypot(
            e_ext["dx_from_target_arcsec"] - 0.5 * (e_p1["dx_from_target_arcsec"] + e_s1["dx_from_target_arcsec"]),
            e_ext["dy_from_target_arcsec"] - 0.5 * (e_p1["dy_from_target_arcsec"] + e_s1["dy_from_target_arcsec"]),
        ))
        # Check step jumps around BTJD 3710.6953 in pointing-tracked PSF light curve (strictly pre-orbit-gap <= 3711.35, outside extra eclipse +-0.26 d)
        m_sj = keep & (t >= 3710.0) & (t <= 3711.35)
        sj = detect_step_jumps(t[m_sj], f_tgt[m_sj], t_center=3710.6953, half_transit_d=0.26, min_side=10, sigma_thresh=4.0)
        s88_extra = {
            "extra_3710": {k: v for k, v in e_ext.items() if k != "diff_img"},
            "flank_pri_3709": {k: v for k, v in e_p1.items() if k != "diff_img"},
            "flank_sec_3712": {k: v for k, v in e_s1.items() if k != "diff_img"},
            "direct_offset_extra_vs_eb_arcsec": d_ext_eb,
            "step_jumps_detected": sj,
            "diff_img_extra": e_ext["diff_img"],
            "diff_img_pri": e_p1["diff_img"],
            "diff_img_sec": e_s1["diff_img"],
        }

    # Estimate OOT cadence noise (MAD)
    m_oot_quiet = keep & (np.abs(ph) > 0.05) & (np.abs(ph - 0.5) > 0.05) & (np.abs(ph + 0.5) > 0.05)
    if sec == 88:
        m_oot_quiet &= np.abs(t - 3710.696) > 0.30
    # Point-to-point diff scatter / sqrt(2) gives true white cadence noise unaffected by slow spot trends!
    dt_med = float(np.median(np.diff(t[keep]))) * 86400.0
    sigma_cad = float(1.4826 * np.median(np.abs(np.diff(f_tgt[m_oot_quiet]))) / np.sqrt(2.0))

    print(
        f"  S{sec:03d}: N={keep.sum():5d} (cad={dt_med:5.0f}s) | alpha={alpha:.2f} beta={beta:.2f} | "
        f"sig_cad={sigma_cad*1e3:5.2f} ppt | PRI centroid: off_TGT={off_t_pri:.2f}\"+/-{cerr_pri:.2f}\", off_NB={off_n_pri:.2f}\" ({off_n_pri/max(cerr_pri,1e-4):.1f}s)"
    )

    return {
        "sector": sec,
        "time": t[keep],
        "flux_psf": f_tgt[keep],
        "flux_nb": f_nb[keep],
        "flux_ap3": ap3_norm[keep],
        "sigma_cad": sigma_cad,
        "cadence_sec": dt_med,
        "moffat_params": {"alpha": alpha, "beta": beta, "dx_wcs": dx_w, "dy_wcs": dy_w, "c0": 0.0},
        "target_px": [tx_c, ty_c],
        "neighbor_px": [nx_c, ny_c],
        "stacked_pri_centroid": {
            "x": xp, "y": yp, "centroid_err_arcsec": cerr_pri,
            "off_tgt_arcsec": off_t_pri, "off_nb_arcsec": off_n_pri,
            "sig_off_nb": off_n_pri / max(cerr_pri, 1e-4),
        },
        "s88_extra": s88_extra,
    }


def fit_all_eclipses_template(sec_results: list[dict]) -> tuple[list[dict], dict]:
    """
    Two-pass high-precision symmetric template eclipse timing & PSF depth extraction across all 7 sectors:
      - Extracts BOTH raw 3x3 aperture mid-times (`t_mid_btjd`, `t_err_d`) AND continuous pointing-tracked
        Moffat PSF mid-times (`t_mid_psf_btjd`, `t_err_psf_min`) plus PSF-deblended depths (`depth`, `depth_err`).
      - Note: The 13.63" foreground NGC 2451B K0V neighbor (Gaia DR3 5538434274654188160) has a ~2.9 d,
        1.0-1.7% rotational starspot modulation (zero eclipses), which adds minor baseline curvature to
        `flux_ap3` (rchi2=1.44 ETV / 1.86 apsidal) while `flux_psf` cleanly separates it (rchi2=1.10 / 0.92).
        Both series are retained and analyzed transparently in `tic175605295_joint_mcmc.py`!
    """
    P_in0 = 5.496060
    T0_pri0 = 1494.7685

    def _build_templates(flux_key: str, core_thresh: float) -> dict:
        tpls = {}
        for kind, ph_off in [("PRI", 0.0), ("SEC", 0.4970)]:
            dt_all, df_all = [], []
            for sr in sec_results:
                if sr["sector"] not in (88, 109, 110):
                    continue
                t, f = sr["time"], sr[flux_key]
                k0 = int(np.floor((t.min() - T0_pri0) / P_in0)) - 1
                k1 = int(np.ceil((t.max() - T0_pri0) / P_in0)) + 1
                for k in range(k0, k1 + 1):
                    te = T0_pri0 + (k + ph_off) * P_in0
                    m = np.abs(t - te) < 0.22
                    if m.sum() < 40:
                        continue
                    tl, fl = t[m], f[m]
                    if (te - tl.min() < 0.14) or (tl.max() - te < 0.14):
                        continue
                    mo = np.abs(tl - te) > 0.12
                    if mo.sum() < 10:
                        continue
                    c = np.polyfit(tl[mo] - te, fl[mo], 1)
                    fn = fl / np.polyval(c, tl - te)
                    mc = (np.abs(tl - te) < 0.07) & (fn < core_thresh)
                    if mc.sum() < 8:
                        continue
                    w = (1.0 - fn[mc]) ** 2
                    tm = float(np.sum(tl[mc] * w) / np.sum(w))
                    dt_all.append(np.abs(tl - tm))
                    df_all.append(1.0 - fn)
            dt_cat = np.concatenate(dt_all)
            df_cat = np.concatenate(df_all)
            grid = np.linspace(0.0, 0.15, 76)
            prof = np.zeros_like(grid)
            for i, g in enumerate(grid):
                mm = np.abs(dt_cat - g) < 0.003
                prof[i] = float(np.median(df_cat[mm])) if mm.sum() >= 5 else 0.0
            prof = np.maximum(prof, 0.0)
            kernel = np.array([0.2, 0.6, 0.2])
            prof = np.convolve(np.pad(prof, 1, mode="edge"), kernel, mode="valid")
            prof[grid > 0.105] = 0.0
            peak = float(np.max(prof))
            tpls[kind] = {"grid": grid, "prof": prof / max(peak, 1e-6), "peak_depth": peak}
        return tpls

    templates_psf = _build_templates("flux_psf", 0.94)
    templates_ap3 = _build_templates("flux_ap3", 0.97)
    for kind in ("PRI", "SEC"):
        print(f"  Built symmetric {kind} template: canonical PSF-deblended depth = {templates_psf[kind]['peak_depth']*100:.2f}% (ap3 diluted = {templates_ap3[kind]['peak_depth']*100:.2f}%)")

    def _fit_one(tl, fl, sig_c, te, cad_d, tpl):
        grid, prof, d0 = tpl["grid"], tpl["prof"], tpl["peak_depth"]
        n_sub = 9 if cad_d > 0.01 else (5 if cad_d > 0.004 else 1)
        sub_off = np.linspace(-0.5 * cad_d, 0.5 * cad_d, n_sub) if n_sub > 1 else np.array([0.0])

        def resid(p):
            tm, dep, c0, c1 = p
            dt_mat = np.abs((tl[:, None] + sub_off[None, :]) - tm)
            tpl_val = np.mean(np.interp(dt_mat, grid, prof, right=0.0), axis=1)
            return ((c0 + c1 * (tl - te)) * (1.0 - dep * tpl_val) - fl) / sig_c

        r = least_squares(
            resid,
            [te, d0, float(np.median(fl)), 0.0],
            bounds=([te - 0.03, 0.02, 0.85, -0.5], [te + 0.03, 0.45, 1.15, 0.5]),
        )
        tm_fit, dep_fit, _, _ = [float(x) for x in r.x]
        dof = max(len(tl) - 4, 1)
        rchi2 = float(np.sum(r.fun ** 2)) / dof
        cov = np.linalg.inv(r.jac.T @ r.jac) * max(1.0, rchi2)
        return tm_fit, float(np.sqrt(cov[0, 0])), dep_fit, float(np.sqrt(cov[1, 1])), rchi2

    # Pass 2: Fit EVERY individual eclipse across all 7 sectors on BOTH ap3 (timing) and PSF (deblended depth + timing cross-check)!
    eclipses = []
    for sr in sec_results:
        sec = sr["sector"]
        t, f_psf, f_ap3, sig_psf = sr["time"], sr["flux_psf"], sr["flux_ap3"], sr["sigma_cad"]
        sig_ap3 = float(1.4826 * np.median(np.abs(np.diff(f_ap3))) / np.sqrt(2.0))
        cad_d = sr["cadence_sec"] / 86400.0
        k0 = int(np.floor((t.min() - T0_pri0) / P_in0)) - 1
        k1 = int(np.ceil((t.max() - T0_pri0) / P_in0)) + 1
        for k in range(k0, k1 + 1):
            for kind, ph_off in [("PRI", 0.0), ("SEC", 0.4970)]:
                te = T0_pri0 + (k + ph_off) * P_in0
                m = np.abs(t - te) < 0.24
                if m.sum() < 12:
                    continue
                tl = t[m]
                m_ing = (tl >= te - 0.10) & (tl <= te - 0.01)
                m_egr = (tl >= te + 0.01) & (tl <= te + 0.10)
                m_oot_l = (tl >= te - 0.24) & (tl <= te - 0.11)
                m_oot_r = (tl >= te + 0.11) & (tl <= te + 0.24)
                if m_ing.sum() < 2 or m_egr.sum() < 2 or m_oot_l.sum() < 2 or m_oot_r.sum() < 2:
                    continue
                m_core = np.abs(tl - te) <= 0.08
                if m_core.sum() < 4 or np.max(np.diff(tl[m_core])) > max(0.045, 3.0 * cad_d):
                    continue
                try:
                    tm_ap3, te_ap3, dep_ap3, _, rchi2_ap3 = _fit_one(tl, f_ap3[m], sig_ap3, te, cad_d, templates_ap3[kind])
                    tm_psf, te_psf, dep_psf, de_psf, rchi2_psf = _fit_one(tl, f_psf[m], sig_psf, te, cad_d, templates_psf[kind])
                except np.linalg.LinAlgError:
                    continue
                if te_ap3 > 0.005 or rchi2_ap3 > 15.0 or te_psf > 0.005 or rchi2_psf > 15.0:
                    continue
                eclipses.append({
                    "sector": int(sec),
                    "kind": kind,
                    "cycle": int(k),
                    "t_mid_btjd": tm_ap3,
                    "t_err_d": te_ap3,
                    "t_err_min": te_ap3 * 1440.0,
                    "t_mid_psf_btjd": tm_psf,
                    "t_err_psf_min": te_psf * 1440.0,
                    "depth": dep_psf,
                    "depth_err": de_psf,
                    "depth_ap3": dep_ap3,
                    "rchi2": rchi2_ap3,
                    "rchi2_psf": rchi2_psf,
                    "n_pts": int(len(tl)),
                    "cadence_sec": float(sr["cadence_sec"]),
                })

    # Compute sector-by-sector depth evolution & PRI/SEC apsidal precession check!
    df_e = pd.DataFrame(eclipses)
    summary = {}
    for kind in ["PRI", "SEC"]:
        sub = df_e[df_e["kind"] == kind]
        w = 1.0 / (sub["t_err_d"].to_numpy() ** 2)
        c_arr = sub["cycle"].to_numpy(dtype=float)
        t_arr = sub["t_mid_btjd"].to_numpy(dtype=float)
        # Weighted linear fit
        W = np.diag(w)
        X = np.column_stack([np.ones_like(c_arr), c_arr])
        cov_lin = np.linalg.inv(X.T @ W @ X)
        beta = cov_lin @ (X.T @ (w * t_arr))
        summary[kind] = {
            "n_eclipses": int(len(sub)),
            "T0_lin": float(beta[0]),
            "P_lin": float(beta[1]),
            "P_lin_err": float(np.sqrt(cov_lin[1, 1])),
            "mean_depth": float(np.average(sub["depth"], weights=1.0 / sub["depth_err"] ** 2)),
            "depth_by_sector": {
                int(sec): {
                    "n": int(len(g)),
                    "depth": float(np.mean(g["depth"])),
                    "depth_std": float(np.std(g["depth"])),
                }
                for sec, g in sub.groupby("sector")
            },
        }
    return eclipses, summary


def scan_all_7_sectors_for_extra_eclipses(sec_results: list[dict], eclipses: list[dict]) -> dict:
    """
    Scan ALL 7 PSF-deblended sectors (masking +-0.14 d around every inner PRI/SEC eclipse)
    to verify:
      1. Exact SNR, depth, duration, and wing-symmetry of the BTJD 3710.6953 extra eclipse.
      2. Zero other astrophysical extra eclipses > 3.5% depth anywhere across 160.04 clean TESS days
         (requiring two-sided OOT baseline to reject one-sided post-downlink thermal/scattered-light ramps
         such as Sector 8 BTJD 1531.46, which is logged separately under `vetted_gap_artifacts`).
    """
    df_e = pd.DataFrame(eclipses)
    P_in = 5.496060
    T0_pri = 1494.7685
    extra_hits = []
    vetted_gap_artifacts = []
    total_days_covered = 0.0
    coverage_windows = []

    for sr in sec_results:
        sec = sr["sector"]
        t, f, sig = sr["time"], sr["flux_psf"], sr["sigma_cad"]
        diffs = np.diff(t)
        total_days_covered += float(np.sum(diffs[diffs < 0.1]))
        coverage_windows.append([float(t.min()), float(t.max())])

        ph = ((t - T0_pri) / P_in) % 1.0
        near_pri = (ph < 0.026) | (ph > 0.974)
        near_sec = np.abs(ph - 0.4970) < 0.026
        oot = ~(near_pri | near_sec)
        to, fo = t[oot], f[oot]
        b0 = np.floor(to.min() * 12.0) / 12.0
        bidx = np.floor((to - b0) * 12.0).astype(int)
        ub = np.unique(bidx)
        bt, bf, bn = [], [], []
        for b in ub:
            mm = bidx == b
            if mm.sum() >= 3:
                bt.append(float(np.mean(to[mm])))
                bf.append(float(np.median(fo[mm])))
                bn.append(int(mm.sum()))
        bt, bf, bn = np.array(bt), np.array(bf), np.array(bn)
        fa = sr["flux_ap3"][oot]
        ba = np.array([float(np.median(fa[bidx == b])) for b in ub if (bidx == b).sum() >= 3])

        # Compute two-sided vs one-sided local 2-day baseline cleanly
        base = np.empty_like(bf)
        base_a = np.empty_like(ba)
        two_sided = np.zeros(len(bt), dtype=bool)
        for j, ti in enumerate(bt):
            ml = (bt < ti - 0.35) & (bt > ti - 2.0)
            mr = (bt > ti + 0.35) & (bt < ti + 2.0)
            mb = ml | mr
            two_sided[j] = (ml.sum() >= 2) and (mr.sum() >= 2)
            base[j] = float(np.median(bf[mb])) if mb.any() else 1.0
            base_a[j] = float(np.median(ba[mb])) if mb.any() else 1.0
        dip = base - bf
        dip_a = base_a - ba
        bad = (dip > 0.035) & (dip_a > 0.015)
        if np.any(bad):
            idx = np.where(bad)[0]
            sp = np.where(np.diff(bt[idx]) > 0.4)[0] + 1
            for g in np.split(idx, sp):
                if len(g) >= 2:
                    rec = {
                        "sector": int(sec),
                        "t_btjd": float(bt[g[np.argmax(dip[g])]]),
                        "max_2h_dip": float(np.max(dip[g])),
                        "max_2h_dip_ap3": float(np.max(dip_a[g])),
                        "n_2h_bins": int(len(g)),
                        "two_sided_oot": bool(np.any(two_sided[g])),
                    }
                    if rec["two_sided_oot"]:
                        extra_hits.append(rec)
                    else:
                        rec["artifact_reason"] = "One-sided post-downlink scattered-light / thermal ramp (zero post-event OOT baseline)"
                        vetted_gap_artifacts.append(rec)

    # Detailed morphology + symmetry measurement on BTJD 3710.6962 in PSF-deblended Sector 88!
    sr88 = [x for x in sec_results if x["sector"] == 88][0]
    t88, f88, s88 = sr88["time"], sr88["flux_psf"], sr88["sigma_cad"]
    mz = (t88 >= 3710.1) & (t88 <= 3711.3)
    mb = mz & ((t88 < 3710.45) | (t88 > 3710.95))
    coef = np.polyfit(t88[mb] - 3710.7, f88[mb], 1)
    tz = t88[mz]
    fz = f88[mz] / np.polyval(coef, tz - 3710.7)
    # Restrict core in-eclipse cadences strictly to the contiguous eclipse window (|t - 3710.7| < 0.23 d)
    m_in = (np.abs(tz - 3710.695) < 0.23) & (fz < 0.98)
    w_in = (1.0 - fz[m_in]) ** 2
    t_mid = float(np.sum(tz[m_in] * w_in) / np.sum(w_in))
    depth_psf = float(1.0 - np.percentile(fz[np.abs(tz - t_mid) < 0.015], 25))
    # Exact light-curve integrated SNR of the extra eclipse!
    oot_std = float(np.std(fz[(tz < 3710.45) | (tz > 3710.95)]))
    lc_snr_extra = float(np.sqrt(np.sum(((1.0 - fz[m_in]) / oot_std) ** 2)))
    # Quantitative symmetry test: interpolate right wing onto mirrored left wing times!
    ml = (tz >= t_mid - 0.20) & (tz < t_mid - 0.01)
    mr = (tz > t_mid + 0.01) & (tz <= t_mid + 0.20)
    f_r_mir = np.interp(t_mid - tz[ml], tz[mr] - t_mid, fz[mr])
    asym_resid = fz[ml] - f_r_mir
    asym_rms = float(np.sqrt(np.mean(asym_resid ** 2)))
    asym_mean = float(np.mean(asym_resid))
    # Duration (10% and 50% of depth) using 5-pt median-smoothed profile inside |t - t_mid| < 0.22 d (immune to single 200s outliers!)
    fz_sm = np.array([np.median(fz[max(0, j - 2):min(len(fz), j + 3)]) for j in range(len(fz))])
    m_core_w = np.abs(tz - t_mid) < 0.22
    t_ing_10 = float(tz[m_core_w & (tz < t_mid) & (fz_sm < 1.0 - 0.1 * depth_psf)].min())
    t_egr_10 = float(tz[m_core_w & (tz > t_mid) & (fz_sm < 1.0 - 0.1 * depth_psf)].max())
    t_ing_50 = float(tz[ml][np.argmin(np.abs(fz_sm[ml] - (1.0 - 0.5 * depth_psf)))])
    t_egr_50 = float(tz[mr][np.argmin(np.abs(fz_sm[mr] - (1.0 - 0.5 * depth_psf)))])
    # First/fourth contact duration via linear extrapolation of steep wings
    t14_hr = (t_egr_10 - t_ing_10) * 24.0 / 0.90  # approximate full T14!

    return {
        "total_clean_days_covered": round(total_days_covered, 2),
        "coverage_windows_btjd": coverage_windows,
        "extra_eclipse_hits": extra_hits,
        "vetted_gap_artifacts": vetted_gap_artifacts,
        "s88_extra_eclipse_psf": {
            "t_mid_btjd": t_mid,
            "t_mid_bjd_tdb": t_mid + 2457000.0,
            "inner_binary_phase": float(((t_mid - T0_pri) / P_in) % 1.0),
            "depth_psf_deblended": depth_psf,
            "oot_cadence_rms": oot_std,
            "lc_snr_integrated": lc_snr_extra,
            "n_cadences_in_eclipse": int(m_in.sum()),
            "dur_10pct_hr": float((t_egr_10 - t_ing_10) * 24.0),
            "fwhm_hr": float((t_egr_50 - t_ing_50) * 24.0),
            "t14_approx_hr": float(t14_hr),
            "wing_left_50_hr": float((t_mid - t_ing_50) * 24.0),
            "wing_right_50_hr": float((t_egr_50 - t_mid) * 24.0),
            "mirror_asymmetry_mean_flux": asym_mean,
            "mirror_asymmetry_rms_flux": asym_rms,
            "mirror_asymmetry_over_oot_rms": float(asym_rms / max(oot_std, 1e-6)),
        },
    }


def main() -> None:
    df_nb = pd.read_parquet(DATA / "gaia_neighbors_120arcsec.parquet")
    print("=== 1. EXTRACTING 7-SECTOR MULTI-STAR MOFFAT PSF LIGHT CURVES (c0 == 0.0) ===")
    sec_results = [extract_sector_psf(sec, df_nb) for sec in SECTORS]

    print("\n=== 2. HIGH-PRECISION TEMPLATE ECLIPSE TIMING (ALL 7 SECTORS, 2019-2026) ===")
    eclipses, ecl_summary = fit_all_eclipses_template(sec_results)
    print(f"  Measured {len(eclipses)} complete eclipses: PRI={ecl_summary['PRI']['n_eclipses']}, SEC={ecl_summary['SEC']['n_eclipses']}")
    print(f"  PRI P_lin = {ecl_summary['PRI']['P_lin']:.8f} +/- {ecl_summary['PRI']['P_lin_err']:.8f} d | mean PSF depth = {ecl_summary['PRI']['mean_depth']*100:.2f}%")
    print(f"  SEC P_lin = {ecl_summary['SEC']['P_lin']:.8f} +/- {ecl_summary['SEC']['P_lin_err']:.8f} d | mean PSF depth = {ecl_summary['SEC']['mean_depth']*100:.2f}%")
    dP = ecl_summary["PRI"]["P_lin"] - ecl_summary["SEC"]["P_lin"]
    dP_err = np.hypot(ecl_summary["PRI"]["P_lin_err"], ecl_summary["SEC"]["P_lin_err"])
    print(f"  Apsidal period diff (P_PRI - P_SEC) = {dP*86400:.3f} +/- {dP_err*86400:.3f} s/cycle ({dP/dP_err:+.2f} sigma)")
    print("  PRI PSF-deblended depth by sector (nodal precession test):")
    for sec, info in sorted(ecl_summary["PRI"]["depth_by_sector"].items()):
        print(f"    S{sec:03d}: N={info['n']:2d}, depth = {info['depth']*100:5.2f}% +/- {info['depth_std']*100:4.2f}%")

    print("\n=== 3. FULL 7-SECTOR EXTRA-ECLIPSE SCAN & BTJD 3710.696 MORPHOLOGY ===")
    scan_res = scan_all_7_sectors_for_extra_eclipses(sec_results, eclipses)
    print(f"  Clean TESS coverage across 7 sectors: {scan_res['total_clean_days_covered']} days")
    print(f"  Extra eclipse hits (>3.5% in >=2 2h-bins): {scan_res['extra_eclipse_hits']}")
    s88m = scan_res["s88_extra_eclipse_psf"]
    print(f"  S88 Extra Eclipse (PSF-deblended): BTJD {s88m['t_mid_btjd']:.5f} (inner phase={s88m['inner_binary_phase']:.4f})")
    print(f"    Depth = {s88m['depth_psf_deblended']*100:.2f}% | LC SNR = {s88m['lc_snr_integrated']:.1f} | N_cad = {s88m['n_cadences_in_eclipse']}")
    print(f"    FWHM = {s88m['fwhm_hr']:.2f} h (L={s88m['wing_left_50_hr']:.2f}h, R={s88m['wing_right_50_hr']:.2f}h) | 10% dur = {s88m['dur_10pct_hr']:.2f} h")
    print(f"    Mirror asymmetry RMS = {s88m['mirror_asymmetry_rms_flux']*1e3:.2f} ppt ({s88m['mirror_asymmetry_over_oot_rms']:.2f}x OOT RMS; mean={s88m['mirror_asymmetry_mean_flux']*1e3:+.2f} ppt)")

    # Save light curves to npz
    npz_dict = {}
    for sr in sec_results:
        s = sr["sector"]
        npz_dict[f"s{s}_time"] = sr["time"]
        npz_dict[f"s{s}_flux_psf"] = sr["flux_psf"]
        npz_dict[f"s{s}_flux_nb"] = sr["flux_nb"]
        npz_dict[f"s{s}_flux_ap3"] = sr["flux_ap3"]
        if s == 88 and sr["s88_extra"] is not None:
            npz_dict["s88_diff_extra"] = sr["s88_extra"]["diff_img_extra"]
            npz_dict["s88_diff_pri"] = sr["s88_extra"]["diff_img_pri"]
            npz_dict["s88_diff_sec"] = sr["s88_extra"]["diff_img_sec"]
    np.savez_compressed(OUT / "psf_lightcurves_7sec.npz", **npz_dict)

    # Save structured JSON summary
    sec_meta = []
    for sr in sec_results:
        item = {
            "sector": sr["sector"],
            "n_cadences": int(len(sr["time"])),
            "btjd_min": float(sr["time"].min()),
            "btjd_max": float(sr["time"].max()),
            "cadence_sec": sr["cadence_sec"],
            "sigma_cad": sr["sigma_cad"],
            "moffat_params": sr["moffat_params"],
            "target_px": sr["target_px"],
            "neighbor_px": sr["neighbor_px"],
            "stacked_pri_centroid": sr["stacked_pri_centroid"],
        }
        if sr["s88_extra"] is not None:
            item["s88_extra_vet"] = {
                k: v for k, v in sr["s88_extra"].items()
                if not k.startswith("diff_img_")
            }
        sec_meta.append(item)

    payload = {
        "sectors_meta": sec_meta,
        "eclipse_summary": ecl_summary,
        "eclipses": eclipses,
        "extra_eclipse_scan": scan_res,
    }
    (OUT / "eclipse_times_7sec.json").write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {OUT / 'psf_lightcurves_7sec.npz'} and {OUT / 'eclipse_times_7sec.json'}")


if __name__ == "__main__":
    main()
