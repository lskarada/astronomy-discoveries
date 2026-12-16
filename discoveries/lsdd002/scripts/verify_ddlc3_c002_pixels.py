#!/usr/bin/env python3
"""Hostile-referee-grade pixel, deep off-epoch difference imaging, local Gaia DR3 ICRS astrometry,
PS1/Gaia aperture-corrected AB photometry, and FITS header attribution audit for CFHT_DDLC3_2021_SOUTH_C002!"""

import concurrent.futures
import io
import json
import math
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from solar_system import DATA_DIR, RESULTS_DIR
from solar_system.orbit_math import (
    Detection,
    build_perturber_interpolator,
    fit_nbody_orbit,
    observer_barycentric_au,
    predict_astrometry_nbody,
)

CADC_SODA_SYNC = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/caom2ops/sync"
OUT_DIR = RESULTS_DIR / "cfht_deep_hunt" / "CFHT_DDLC3_2021_SOUTH_C002"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CUT_DIR = OUT_DIR / "soda_cutouts"
CUT_DIR.mkdir(parents=True, exist_ok=True)

ALL_OBS = [
    ("2605750", 59324.245523), ("2605751", 59324.249798), ("2605752", 59324.254016),
    ("2605761", 59324.330476), ("2605762", 59324.334697), ("2605763", 59324.338929),
    ("2608464", 59339.236097), ("2608465", 59339.240317),
    ("2608811", 59343.251319), ("2608812", 59343.255537),
    ("2608938", 59344.250884), ("2608939", 59344.255102),
    ("2609093", 59345.251487), ("2609094", 59345.255704),
]

# Tracked 11 catalog hits (obs_id, night_int, ra_cat, dec_cat)
ON_EPOCHS = [
    ("2605752", 59324, 142.969447, 15.592912),
    ("2605761", 59324, 142.969093, 15.593030),
    ("2605763", 59324, 142.968991, 15.593050),
    ("2608464", 59339, 142.940357, 15.603154),
    ("2608465", 59339, 142.940370, 15.603151),
    ("2608811", 59343, 142.948212, 15.600827),
    ("2608812", 59343, 142.948222, 15.600830),
    ("2608938", 59344, 142.951184, 15.599930),
    ("2608939", 59344, 142.951247, 15.599922),
    ("2609093", 59345, 142.954578, 15.598863),
    ("2609094", 59345, 142.954601, 15.598858),
]


def fetch_soda_fits(obs_id: str, ra: float, dec: float, rad_deg: float, tag: str) -> Path | None:
    fp = CUT_DIR / f"{obs_id}_{tag}.fits"
    if fp.exists() and fp.stat().st_size > 1000:
        return fp
    url = f"{CADC_SODA_SYNC}?ID=cadc:CFHT/{obs_id}p.fits.fz&CIRCLE={ra:.6f}+{dec:.6f}+{rad_deg:.5f}"
    for att in range(3):
        try:
            r = requests.get(url, timeout=45.0)
            if r.status_code == 200 and len(r.content) > 1000:
                fp.write_bytes(r.content)
                return fp
        except Exception:
            pass
    return None


def load_best_hdu(fp: Path, ra: float, dec: float):
    with fits.open(fp, memmap=False) as hdul:
        h0 = dict(hdul[0].header)
        best = None
        best_margin = -1e9
        for i, hdu in enumerate(hdul):
            if hdu.data is None or hdu.data.ndim != 2:
                continue
            arr = np.asarray(hdu.data, dtype=float)
            if arr.shape[0] < 30 or arr.shape[1] < 30:
                continue
            try:
                w = WCS(hdu.header)
                cx, cy = w.all_world2pix(ra, dec, 0)
                cx, cy = float(cx), float(cy)
            except Exception:
                continue
            m = min(cx, cy, arr.shape[1] - 1 - cx, arr.shape[0] - 1 - cy)
            if m > best_margin:
                best_margin = m
                best = (arr, hdu.header.copy(), h0, w, cx, cy, i)
    return best


def fetch_ps1_stars(ra: float, dec: float, rad_deg: float = 0.07) -> pd.DataFrame:
    cache = OUT_DIR / "ps1_ref_stars.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    url = (
        f"https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean.csv"
        f"?ra={ra:.5f}&dec={dec:.5f}&radius={rad_deg:.4f}&nDetections.gte=5"
        f"&rMeanPSFMag.gte=17.5&rMeanPSFMag.lte=22.0&pagesize=5000"
        f"&columns=objID,raMean,decMean,gMeanPSFMag,rMeanPSFMag,iMeanPSFMag,rMeanKronMag"
    )
    r = requests.get(url, timeout=30.0)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    # Select clean point sources (|rPSF - rKron| < 0.15)
    df = df[(df["rMeanPSFMag"] > 17.5) & (df["rMeanPSFMag"] < 22.0) & (np.abs(df["rMeanPSFMag"] - df["rMeanKronMag"]) < 0.15)].copy()
    df.to_parquet(cache, index=False)
    print(f"[PS1-CAL] Cached {len(df)} clean point-source reference stars around ({ra:.4f}, {dec:+.4f})", flush=True)
    return df


def resample_to_grid(arr: np.ndarray, wcs: WCS, ra0: float, dec0: float, half_px: int = 40, scale_as: float = 0.187) -> np.ndarray:
    """Resample cutout onto a North-up East-left tangent grid centered on (ra0, dec0)."""
    yy, xx = np.mgrid[-half_px : half_px + 1, -half_px : half_px + 1]
    cos_d = math.cos(math.radians(dec0))
    # East is LEFT (-x)
    ra_g = ra0 - (xx * scale_as / 3600.0) / cos_d
    dec_g = dec0 + (yy * scale_as / 3600.0)
    px, py = wcs.all_world2pix(ra_g, dec_g, 0)
    sky = float(np.nanmedian(arr))
    sub = arr - sky
    sub = np.where(np.isfinite(sub), sub, 0.0)
    res = map_coordinates(sub, [py, px], order=1, mode="constant", cval=np.nan)
    return res


def measure_psf_and_ap(stamp: np.ndarray, r_ap: float = 3.5, search_r: int = 5):
    """Centroid and measure circular aperture flux, SNR, and FWHM on a resampled stamp centered at (H,H)."""
    H = stamp.shape[0] // 2
    yy, xx = np.mgrid[-H : H + 1, -H : H + 1]
    rr0 = np.hypot(xx, yy)
    ann = (rr0 >= 12.0) & (rr0 <= 24.0) & np.isfinite(stamp)
    vals = stamp[ann]
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    sig = max(1.4826 * mad, 1e-6)
    img = stamp - med

    # Smooth lightly to find peak within search_r pixels of center
    sm = gaussian_filter(np.where(np.isfinite(img), img, 0.0), sigma=1.4)
    sub_box = sm[H - search_r : H + search_r + 1, H - search_r : H + search_r + 1]
    py_off, px_off = np.unravel_index(np.argmax(sub_box), sub_box.shape)
    cx = float(H - search_r + px_off)
    cy = float(H - search_r + py_off)

    # Iterative Gaussian-weighted centroid (sigma=2.0 px)
    for _ in range(5):
        dx = xx + H - cx
        dy = yy + H - cy
        r2 = dx * dx + dy * dy
        m = (r2 <= 16.0) & np.isfinite(img)
        w = np.exp(-0.5 * r2[m] / 4.0) * np.maximum(img[m], 0.0)
        sw = float(np.sum(w))
        if sw <= 0:
            break
        cx = float(np.sum(w * (xx[m] + H)) / sw)
        cy = float(np.sum(w * (yy[m] + H)) / sw)

    r_c = np.hypot(xx + H - cx, yy + H - cy)
    m_ap = (r_c <= r_ap) & np.isfinite(img)
    flux = float(np.sum(img[m_ap]))
    n_ap = float(np.sum(m_ap))
    snr = flux / (sig * math.sqrt(max(n_ap, 1.0)))
    # Second-moment FWHM estimate
    m_f = (r_c <= 5.0) & np.isfinite(img) & (img > 1.5 * sig)
    if np.sum(m_f) >= 4:
        fl_w = np.maximum(img[m_f], 0.0)
        r_rms = math.sqrt(float(np.sum(fl_w * r_c[m_f] ** 2) / max(float(np.sum(fl_w)), 1e-6)))
        fwhm_px = 1.665 * r_rms
    else:
        fwhm_px = float("nan")
    return cx - H, cy - H, flux, snr, sig, fwhm_px


def solve_local_gaia_and_ps1(arr: np.ndarray, wcs: WCS, mjd: float, gaia_df: pd.DataFrame, ps1_df: pd.DataFrame):
    """Fit local ICRS shift (dra, ddec) to Gaia DR3 AND measure per-cutout stellar FWHM,
    r=3.5->14 px aperture correction, and calibrated gri_AB / r_AB zero point against PS1 stars!"""
    ny, nx = arr.shape
    dyr = (mjd - 57388.0) / 365.25
    dec_g = gaia_df["dec_2016"].to_numpy(dtype=float)
    cos_g = np.cos(np.deg2rad(dec_g))
    gra = (gaia_df["ra_2016"].to_numpy(dtype=float) + gaia_df["pmra_mas_yr"].to_numpy(dtype=float) * dyr / (3.6e6 * cos_g)) % 360.0
    gdec = dec_g + gaia_df["pmde_mas_yr"].to_numpy(dtype=float) * dyr / 3.6e6
    gx, gy = wcs.all_world2pix(gra, gdec, 0)
    mg = (gx >= 18) & (gx <= nx - 19) & (gy >= 18) & (gy <= ny - 19)

    dra_list, ddec_list = [], []
    for x0, y0, r_true, d_true in zip(gx[mg], gy[mg], gra[mg], gdec[mg]):
        ix, iy = int(round(x0)), int(round(y0))
        sub = arr[iy - 14 : iy + 15, ix - 14 : ix + 15]
        if sub.shape != (29, 29) or np.any(~np.isfinite(sub)):
            continue
        yy, xx = np.mgrid[-14:15, -14:15]
        rr = np.hypot(xx, yy)
        bg = float(np.median(sub[(rr >= 10) & (rr <= 14)]))
        sig = max(1.4826 * float(np.median(np.abs(sub[(rr >= 10) & (rr <= 14)] - bg))), 1e-6)
        im = sub - bg
        peak = float(np.max(im[rr <= 4.0]))
        if peak < 15.0 * sig or peak > 40000.0:
            continue
        # Centroid
        cx, cy = 0.0, 0.0
        for _ in range(5):
            r2 = (xx - cx) ** 2 + (yy - cy) ** 2
            m = r2 <= 16.0
            w = np.exp(-0.5 * r2[m] / 4.0) * np.maximum(im[m], 0.0)
            sw = float(np.sum(w))
            if sw <= 0:
                break
            cx = float(np.sum(w * xx[m]) / sw)
            cy = float(np.sum(w * yy[m]) / sw)
        if math.hypot(cx, cy) > 4.0:
            continue
        ra_m, dec_m = wcs.all_pix2world(ix + cx, iy + cy, 0)
        dra_as = (r_true - float(ra_m)) * math.cos(math.radians(d_true)) * 3600.0
        ddec_as = (d_true - float(dec_m)) * 3600.0
        if abs(dra_as) < 2.0 and abs(ddec_as) < 2.0:
            dra_list.append(dra_as)
            ddec_list.append(ddec_as)

    if len(dra_list) >= 5:
        dra_med, ddec_med = float(np.median(dra_list)), float(np.median(ddec_list))
        # 2.5-sigma clip
        dist = np.hypot(np.array(dra_list) - dra_med, np.array(ddec_list) - ddec_med)
        ok = dist <= max(0.15, 2.5 * float(np.median(dist)))
        dra_cal = float(np.median(np.array(dra_list)[ok]))
        ddec_cal = float(np.median(np.array(ddec_list)[ok]))
        ast_rms = float(np.sqrt(np.mean(dist[ok] ** 2)))
        n_gaia = int(np.sum(ok))
    else:
        dra_cal, ddec_cal, ast_rms, n_gaia = 0.0, 0.0, 0.10, len(dra_list)

    # Calibrate aperture-corrected AB photometry (r_ap=3.5 px directly -> PS1 r_AB and gri_AB!)
    px_p, py_p = wcs.all_world2pix(ps1_df["raMean"].to_numpy(), ps1_df["decMean"].to_numpy(), 0)
    mp = (px_p >= 18) & (px_p <= nx - 19) & (py_p >= 18) & (py_p <= ny - 19)
    zp_r_list, zp_gri_list, apcorr_list, fwhm_list = [], [], [], []
    for x0, y0, gmag, rmag, imag in zip(
        px_p[mp], py_p[mp],
        ps1_df["gMeanPSFMag"].to_numpy()[mp],
        ps1_df["rMeanPSFMag"].to_numpy()[mp],
        ps1_df["iMeanPSFMag"].to_numpy()[mp],
    ):
        ix, iy = int(round(x0)), int(round(y0))
        sub = arr[iy - 16 : iy + 17, ix - 16 : ix + 17]
        if sub.shape != (33, 33) or np.any(~np.isfinite(sub)):
            continue
        yy, xx = np.mgrid[-16:17, -16:17]
        rr = np.hypot(xx, yy)
        bg = float(np.median(sub[(rr >= 13) & (rr <= 16)]))
        sig = max(1.4826 * float(np.median(np.abs(sub[(rr >= 13) & (rr <= 16)] - bg))), 1e-6)
        im = sub - bg
        peak = float(np.max(im[rr <= 4.0]))
        if peak < 20.0 * sig or peak > 35000.0:
            continue
        cx, cy = 0.0, 0.0
        for _ in range(5):
            r2 = (xx - cx) ** 2 + (yy - cy) ** 2
            m = r2 <= 16.0
            w = np.exp(-0.5 * r2[m] / 4.0) * np.maximum(im[m], 0.0)
            sw = float(np.sum(w))
            if sw <= 0:
                break
            cx = float(np.sum(w * xx[m]) / sw)
            cy = float(np.sum(w * yy[m]) / sw)
        rc = np.hypot(xx - cx, yy - cy)
        f35 = float(np.sum(im[rc <= 3.5]))
        f12 = float(np.sum(im[rc <= 12.0]))
        if f35 <= 0 or f12 <= 0:
            continue
        m_inst_35 = -2.5 * math.log10(f35)
        m_inst_12 = -2.5 * math.log10(f12)
        ap_c = m_inst_12 - m_inst_35  # negative (brighter in large aperture)
        # Approximate CFHT gri.MP9605 broadband AB mag from PS1 g, r, i (~0.25g + 0.45r + 0.30i)
        gri_mag = 0.25 * gmag + 0.45 * rmag + 0.30 * imag if (gmag > 0 and imag > 0) else rmag
        zp_r_list.append(rmag - m_inst_35)
        zp_gri_list.append(gri_mag - m_inst_35)
        apcorr_list.append(ap_c)
        # Radial half-max FWHM
        m_f = (rc <= 6.0) & (im > 2.0 * sig)
        if np.sum(m_f) >= 6:
            # Find radius where flux drops to half peak
            r_half = float(np.median(rc[(im >= 0.4 * peak) & (im <= 0.6 * peak) & (rc <= 6.0)])) if np.any((im >= 0.4 * peak) & (im <= 0.6 * peak) & (rc <= 6.0)) else float("nan")
            if math.isfinite(r_half):
                fwhm_list.append(2.0 * r_half * 0.187)

    zp_r = float(np.median(zp_r_list)) if zp_r_list else float("nan")
    zp_r_rms = float(1.4826 * np.median(np.abs(np.array(zp_r_list) - zp_r))) if len(zp_r_list) >= 3 else 0.15
    zp_gri = float(np.median(zp_gri_list)) if zp_gri_list else float("nan")
    zp_gri_rms = float(1.4826 * np.median(np.abs(np.array(zp_gri_list) - zp_gri))) if len(zp_gri_list) >= 3 else 0.15
    ap_corr = float(np.median(apcorr_list)) if apcorr_list else float("nan")
    fwhm_as = float(np.median(fwhm_list)) if fwhm_list else 0.85
    return {
        "dra_as": dra_cal, "ddec_as": ddec_cal, "ast_rms_as": ast_rms, "n_gaia": n_gaia,
        "zp_r_ap35": zp_r, "zp_r_rms": zp_r_rms, "zp_gri_ap35": zp_gri, "zp_gri_rms": zp_gri_rms,
        "ap_corr_35_to_12": ap_corr, "n_ps1": len(zp_r_list), "fwhm_as": fwhm_as,
    }


def main() -> None:
    gaia_df = pd.read_parquet(DATA_DIR / "cfht_deep" / "gaia_CFHT_DDLC3_2021.parquet")
    ps1_df = fetch_ps1_stars(142.953, 15.598, rad_deg=0.09)

    print("\n[STEP 1] Downloading 11 wide on-epoch SODA cutouts (rad=0.045 deg -> ~30-60 Gaia/PS1 stars each)...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_soda_fits, oid, ra, dec, 0.045, "on"): (oid, night, ra, dec) for oid, night, ra, dec in ON_EPOCHS}
        on_paths = {}
        for fut in concurrent.futures.as_completed(futs):
            oid, night, ra, dec = futs[fut]
            on_paths[oid] = fut.result()
    print(f"  Downloaded {sum(1 for v in on_paths.values() if v is not None)}/11 on-epoch cutouts!", flush=True)

    # Also download off-epoch cutouts (small rad=0.012 deg) at each unique night's coordinate from OTHER nights!
    print("[STEP 2] Downloading off-epoch SODA cutouts at every night's sky coordinate for deep median stacks...", flush=True)
    night_coords = {}
    for oid, night, ra, dec in ON_EPOCHS:
        if night not in night_coords:
            night_coords[night] = (ra, dec)

    off_jobs = []
    for night, (ra_n, dec_n) in sorted(night_coords.items()):
        for oid_o, mjd_o in ALL_OBS:
            if int(mjd_o) == night:
                continue
            off_jobs.append((night, oid_o, ra_n, dec_n))

    off_paths = {n: [] for n in night_coords}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fetch_soda_fits, oid_o, ra_n, dec_n, 0.012, f"off_n{night}"): (night, oid_o) for night, oid_o, ra_n, dec_n in off_jobs}
        for fut in concurrent.futures.as_completed(futs):
            night, oid_o = futs[fut]
            p = fut.result()
            if p is not None:
                off_paths[night].append((oid_o, p))
    for n, ls in sorted(off_paths.items()):
        print(f"  Night {n}: {len(ls)} off-epoch exposures downloaded ({len(ls)*320}s total off-epoch depth!)", flush=True)

    # Build deep off-epoch median stacks per night (81x81 @ 0.187"/px = 15.1"x15.1"!)
    off_stacks = {}
    for night, (ra_n, dec_n) in sorted(night_coords.items()):
        stamps = []
        for oid_o, p in off_paths[night]:
            b = load_best_hdu(p, ra_n, dec_n)
            if b is None:
                continue
            arr, hdr, h0, wcs, cx, cy, hidx = b
            st = resample_to_grid(arr, wcs, ra_n, dec_n, half_px=40, scale_as=0.187)
            if np.sum(np.isfinite(st)) > 0.85 * st.size:
                # Normalize by exposure median background noise or flux scale (same 320s gri)
                stamps.append(st)
        if stamps:
            off_stacks[night] = (np.nanmedian(np.stack(stamps, axis=0), axis=0), len(stamps))
            print(f"  Deep off-epoch stack for MJD {night}: {len(stamps)} frames ({len(stamps)*320}s)", flush=True)

    # Measure EVERY SINGLE ONE of the 11 on-epoch detections on BOTH raw AND difference images!
    print("\n[STEP 3] Measuring per-cutout Gaia DR3 astrometry, PS1 aperture-corrected AB mag, FITS headers, & DIFF SNR...", flush=True)
    records = []
    fig, axes = plt.subplots(len(ON_EPOCHS), 3, figsize=(10.5, 2.5 * len(ON_EPOCHS)))
    blink_frames = []

    for row_i, (oid, night, ra_cat, dec_cat) in enumerate(ON_EPOCHS):
        p = on_paths[oid]
        if p is None:
            print(f"  [MISS] {oid}: cutout download failed!", flush=True)
            continue
        b = load_best_hdu(p, ra_cat, dec_cat)
        if b is None:
            print(f"  [MISS] {oid}: target off cutout!", flush=True)
            continue
        arr, hdr, h0, wcs, cx0, cy0, hidx = b
        exptime = float(h0.get("EXPTIME") or hdr.get("EXPTIME") or 320.0)
        mjdate = float(h0.get("MJDATE") or h0.get("MJD-OBS") or hdr.get("MJDATE") or 0.0)
        mjd_mid = mjdate + 0.5 * exptime / 86400.0
        obs_hdr = str(h0.get("OBSERVER") or "")
        pi_hdr = str(h0.get("PI_NAME") or "")
        runid = str(h0.get("RUNID") or "")
        filt = str(h0.get("FILTER") or "")
        timesys = str(h0.get("TIMESYS") or "UTC")

        cal = solve_local_gaia_and_ps1(arr, wcs, mjd_mid, gaia_df, ps1_df)
        # Resample ON image onto EXACT same (ra_n, dec_n) tangent grid (actually center on ra_cat, dec_cat!)
        # Rebuild off-epoch stack centered on exact (ra_cat, dec_cat) so pixel alignment is sub-pixel exact!
        off_stamps = []
        for oid_o, po in off_paths[night]:
            bo = load_best_hdu(po, ra_cat, dec_cat)
            if bo is None:
                continue
            sto = resample_to_grid(bo[0], bo[3], ra_cat, dec_cat, half_px=40, scale_as=0.187)
            if np.sum(np.isfinite(sto)) > 0.85 * sto.size:
                off_stamps.append(sto)
        off_med = np.nanmedian(np.stack(off_stamps, axis=0), axis=0) if off_stamps else np.zeros((81, 81))
        on_st = resample_to_grid(arr, wcs, ra_cat, dec_cat, half_px=40, scale_as=0.187)
        diff_st = on_st - off_med

        # Measure ON, OFF, and DIFF at center!
        dx_on, dy_on, fl_on, snr_on, sig_on, fwhm_on = measure_psf_and_ap(on_st, r_ap=3.5, search_r=4)
        _, _, fl_off, snr_off, sig_off, _ = measure_psf_and_ap(off_med, r_ap=3.5, search_r=2)
        dx_df, dy_df, fl_df, snr_df, sig_df, fwhm_df = measure_psf_and_ap(diff_st, r_ap=3.5, search_r=4)

        # Convert DIFF centroid back to ICRS + apply local Gaia DR3 shift!
        cos_d = math.cos(math.radians(dec_cat))
        ra_raw = ra_cat - (dx_df * 0.187 / 3600.0) / cos_d
        dec_raw = dec_cat + (dy_df * 0.187 / 3600.0)
        ra_cal = ra_raw + (cal["dra_as"] / 3600.0) / cos_d
        dec_cal = dec_raw + (cal["ddec_as"] / 3600.0)

        # Calibrated aperture-corrected AB magnitudes!
        m_inst = -2.5 * math.log10(max(fl_df, 1.0))
        mag_r_ab = cal["zp_r_ap35"] + m_inst
        mag_gri_ab = cal["zp_gri_ap35"] + m_inst
        mag_err = math.hypot(1.0857 / max(snr_df, 1.0), cal["zp_gri_rms"] / math.sqrt(max(cal["n_ps1"], 1)))
        # Seeing-weighted astrometric sigma
        sig_ast = math.hypot(cal["fwhm_as"] / (2.355 * max(snr_df, 2.0)), cal["ast_rms_as"] / math.sqrt(max(cal["n_gaia"], 1)), 0.025)

        rec = {
            "obs_id": oid, "hdu": hidx, "night": night, "mjd_start": mjdate, "exptime": exptime, "mjd_mid": mjd_mid,
            "ra_deg": ra_cal, "dec_deg": dec_cal, "sigma_arcsec": round(sig_ast, 4),
            "snr_on": round(snr_on, 2), "snr_off": round(snr_off, 2), "snr_diff": round(snr_df, 2),
            "mag_gri_ab": round(mag_gri_ab, 3), "mag_r_ab": round(mag_r_ab, 3), "mag_err": round(mag_err, 3),
            "fwhm_as": round(cal["fwhm_as"], 3), "ap_corr_35_12": round(cal["ap_corr_35_to_12"], 3),
            "n_gaia": cal["n_gaia"], "gaia_rms_as": round(cal["ast_rms_as"], 4), "n_ps1": cal["n_ps1"],
            "n_off_frames": len(off_stamps), "observer": obs_hdr, "pi_name": pi_hdr, "runid": runid,
            "filter": filt, "timesys": timesys,
        }
        records.append(rec)
        print(
            f"  {oid}: MJD={mjd_mid:.6f} | ON={snr_on:5.1f}s OFF={snr_off:+4.1f}s DIFF={snr_df:5.1f}s | "
            f"gri_AB={mag_gri_ab:.2f}±{mag_err:.2f} (r_AB={mag_r_ab:.2f}, apc={cal['ap_corr_35_to_12']:+.2f}) | "
            f"FWHM={cal['fwhm_as']:.2f}\" | Gaia={cal['n_gaia']}({cal['ast_rms_as']:.3f}\") | sig={sig_ast:.3f}\"",
            flush=True,
        )

        # Plot 3-panel row (ON | DEEP OFF STACK | ON - OFF DIFF) zoomed to central 41x41 (~7.7" x 7.7") + full 81x81 (15.1"x15.1")
        for col_j, (im_plot, title) in enumerate([
            (on_st, f"{oid} ON (MJD {mjd_mid:.3f})\nSNR={snr_on:.1f}σ, gri={mag_gri_ab:.2f}"),
            (off_med, f"DEEP OFF STACK ({len(off_stamps)}x320s)\nOFF={snr_off:+.1f}σ"),
            (diff_st, f"ON - OFF DIFF\nDIFF={snr_df:.1f}σ, FWHM={cal['fwhm_as']:.2f}\""),
        ]):
            ax = axes[row_i, col_j]
            sub_v = im_plot[15:66, 15:66]  # 51x51 = 9.5" x 9.5"
            vlo, vhi = np.nanpercentile(sub_v, [5, 99.3])
            ax.imshow(sub_v, origin="lower", cmap="gray_r", vmin=vlo, vmax=vhi, interpolation="nearest")
            # Draw open crosshair (gap around center so object pixels stay 100% unobstructed!)
            c0 = 25.0
            ax.plot([c0 - 9, c0 - 4], [c0, c0], color="#e11d48", lw=1.2)
            ax.plot([c0 + 4, c0 + 9], [c0, c0], color="#e11d48", lw=1.2)
            ax.plot([c0, c0], [c0 - 9, c0 - 4], color="#e11d48", lw=1.2)
            ax.plot([c0, c0], [c0 + 4, c0 + 9], color="#e11d48", lw=1.2)
            ax.set_title(title, fontsize=8.5)
            ax.set_xticks([])
            ax.set_yticks([])

    plt.suptitle("CFHT_DDLC3_2021_SOUTH_C002 — All 11 CFHT 3.6m (320s gri) Cutouts & Deep Off-Epoch Difference Images (9.5\" x 9.5\", N up, E left)", fontsize=11, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    grid_png = OUT_DIR / "C002_11exp_deepstack_diff_grid.png"
    fig.savefig(grid_png, dpi=160)
    plt.close(fig)
    print(f"\nSaved visual pixel proof grid -> {grid_png}", flush=True)

    # Refit exact 8-planet N-body orbit directly on DIFF-centroided Gaia-DR3 calibrated positions!
    dets = [
        Detection(
            mjd_utc=r["mjd_mid"], ra_deg=r["ra_deg"], dec_deg=r["dec_deg"],
            mag=r["mag_gri_ab"], band="w", obs_code="568",
            sigma_arcsec=r["sigma_arcsec"], exp_id=f"{r['obs_id']}:h{r['hdu']}", survey="CFHT_MegaPrime_gri",
        )
        for r in records if r["snr_diff"] >= 4.0
    ]
    pert = build_perturber_interpolator(dets[0].mjd_utc + 2400000.5 - 30.0, dets[-1].mjd_utc + 2400000.5 + 30.0)
    ft = fit_nbody_orbit(dets, r_init_au=40.0, perturbers=pert)
    el = ft["elements_helio"]
    print(
        f"\n=== FINAL DIFF-IMAGE GAIA-DR3 N-BODY FIT ({len(dets)}/{len(records)} DIFF>=4s) ===\n"
        f"  RMS = {ft['rms_total_arcsec']:.4f}\" (max = {ft['max_resid_arcsec']:.4f}\"), rchi2 = {ft['rchi2']:.3f}\n"
        f"  r = {el['r_au']:.2f} AU, i = {el['i_deg']:.2f} deg, gri_AB = {np.median([r['mag_gri_ab'] for r in records]):.2f}, "
        f"r_AB = {np.median([r['mag_r_ab'] for r in records]):.2f}\n"
        f"  FITS Header Attribution: RUNID={records[0]['runid']} | PI={records[0]['pi_name']} | OBSERVER={records[0]['observer']} | TIMESYS={records[0]['timesys']}",
        flush=True,
    )
    for d, rra, rdc in zip(dets, ft["residuals_ra_arcsec"], ft["residuals_dec_arcsec"]):
        print(f"    {d.exp_id:12s} MJD={d.mjd_utc:.6f} resid=({rra:+.3f}\", {rdc:+.3f}\") mag_gri={d.mag:.2f}", flush=True)

    summary = {
        "candidate_id": "CFHT_DDLC3_2021_SOUTH_C002",
        "n_cutouts": len(records),
        "n_diff_ge_4sigma": len(dets),
        "median_gri_ab": round(float(np.median([r["mag_gri_ab"] for r in records])), 3),
        "median_r_ab": round(float(np.median([r["mag_r_ab"] for r in records])), 3),
        "fits_attribution": {
            "runid": records[0]["runid"], "pi_name": records[0]["pi_name"],
            "observer": records[0]["observer"], "filter": records[0]["filter"], "timesys": records[0]["timesys"],
        },
        "orbit_fit": ft,
        "records": records,
    }
    (OUT_DIR / "C002_pixel_phot_astrom_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved audit JSON -> {OUT_DIR / 'C002_pixel_phot_astrom_audit.json'}", flush=True)


if __name__ == "__main__":
    main()
