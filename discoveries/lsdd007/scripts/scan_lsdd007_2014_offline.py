#!/usr/bin/env python3
"""Clean, blazing-fast (~20s) OFFLINE shift-and-stack + zero-OFF + 42-obs N-body scan
of all 36 cached 2014 CFHT ll44_00 SODA tiles for LSDD007 (r=48.18 AU, H_r=7.66)."""

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.time import Time
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter, maximum_filter

from solar_system.cfht_gold_vetter import (
    exact_shutter_midpoint_utc,
    fit_cutout_gaia_poly,
    load_best_hdu,
    measure_stamp_psf,
    resample_gaia_registered,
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
OUT_DIR = CDIR / "precovery_2014_ll44"
CUT_DIR = OUT_DIR / "soda_tiles"


def main():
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
    gaia_df = pd.read_parquet(OUT_DIR / "gaia_ll44_2014.parquet")

    exps = [
        ("1735986", 56895.4806 + 130.0 / 86400.0, 260.126),
        ("1735995", 56895.5129 + 130.0 / 86400.0, 260.122),
        ("1736007", 56895.5567 + 130.0 / 86400.0, 260.134),
        ("1736178", 56896.5138 + 160.0 / 86400.0, 320.126),
    ]
    scale_n2_to_n1 = 260.126 / 320.126  # exact exposure ratio!

    mjds_4 = np.array([e[1] for e in exps], dtype=float)
    jd0 = float(clones[0]["jd_tdb_0"])
    pert = build_perturber_interpolator(jd0 - 20.0, float(Time(56905.0, format="mjd", scale="utc").tdb.jd))
    ob4, _ = observer_barycentric_au(mjds_4, ["T14"] * 4)

    lov_pts = []
    for c in clones:
        rp, dp, _ = predict_astrometry_nbody(np.array(c["state_bary_au_aud"]), jd0, mjds_4, ob4, pert)
        lov_pts.append((c["vr_aud"], c["e"], c["a_au"], rp, dp))

    tile_idx = np.linspace(0, len(lov_pts) - 1, 9)
    tiles = []
    for ti, fi in enumerate(tile_idx):
        i0 = int(math.floor(fi))
        i1 = min(len(lov_pts) - 1, i0 + 1)
        frac = fi - i0
        ra_c = (1 - frac) * float(lov_pts[i0][3][0]) + frac * float(lov_pts[i1][3][0])
        dec_c = (1 - frac) * float(lov_pts[i0][4][0]) + frac * float(lov_pts[i1][4][0])
        tiles.append((ti, ra_c, dec_c))

    ra_lov0 = np.array([p[3][0] for p in lov_pts])
    dec_lov0 = np.array([p[4][0] for p in lov_pts])
    ra_lov3 = np.array([p[3][3] for p in lov_pts])
    dec_lov3 = np.array([p[4][3] for p in lov_pts])
    cos_m = math.cos(math.radians(float(np.median(dec_lov0))))
    s_cum = np.zeros(len(lov_pts))
    for i in range(1, len(lov_pts)):
        s_cum[i] = s_cum[i - 1] + math.hypot((ra_lov0[i] - ra_lov0[i - 1]) * cos_m, dec_lov0[i] - dec_lov0[i - 1])
    total_len_deg = float(s_cum[-1])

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

    s_grid = np.arange(0.0, total_len_deg + 0.004, 34.0 / 3600.0)
    raw_cands: list[dict[str, Any]] = []

    for s_val in s_grid:
        s_cl = min(float(s_val), total_len_deg)
        ra0 = float(np.interp(s_cl, s_cum, ra_lov0))
        dec0 = float(np.interp(s_cl, s_cum, dec_lov0))
        ra3 = float(np.interp(s_cl, s_cum, ra_lov3))
        dec3 = float(np.interp(s_cl, s_cum, dec_lov3))
        dt_03 = mjds_4[3] - mjds_4[0]
        vra_as_d = (((ra3 - ra0 + 180.0) % 360.0) - 180.0) * cos_m * 3600.0 / dt_03
        vdc_as_d = (dec3 - dec0) * 3600.0 / dt_03

        ti = min(range(len(tiles)), key=lambda k: math.hypot((tiles[k][1] - ra0) * cos_m, tiles[k][2] - dec0))
        p_n2 = CUT_DIR / f"{exps[3][0]}_tile{ti:02d}.fits"
        if not p_n2.exists():
            continue
        b_n2_n1 = load_best_hdu(p_n2, ra0, dec0)
        if b_n2_n1 is None:
            continue
        arr2, hdr2, h02, wcs2, _, _, _ = b_n2_n1
        sh2, mjd2 = get_local_shift(ti, exps[3][0], arr2, hdr2, h02, wcs2, ra0, dec0)
        if sh2 is None:
            continue

        diffs_n1 = []
        refs_n1_at_n1 = []
        mjds_exact = []
        H = 120
        for k_e in range(3):
            oid = exps[k_e][0]
            p_f = CUT_DIR / f"{oid}_tile{ti:02d}.fits"
            if not p_f.exists():
                break
            b = load_best_hdu(p_f, ra0, dec0)
            if b is None:
                break
            arr, hdr, h0, wcs, _, _, _ = b
            sh, mjd_e = get_local_shift(ti, oid, arr, hdr, h0, wcs, ra0, dec0)
            if sh is None:
                break
            dt_k = mjd_e - exps[0][1]
            ra_k = (ra0 + (vra_as_d * dt_k / 3600.0) / cos_m) % 360.0
            dec_k = dec0 + (vdc_as_d * dt_k / 3600.0)
            st_k = resample_gaia_registered(arr, wcs, sh[0], sh[1], ra_k, dec_k, half_px=H, scale_as=0.187)
            ref_k = resample_gaia_registered(arr2, wcs2, sh2[0], sh2[1], ra_k, dec_k, half_px=H, scale_as=0.187) * scale_n2_to_n1
            # Normalize each difference frame strictly on finite pixels!
            d_k = st_k - ref_k
            fin = d_k[np.isfinite(d_k)]
            if len(fin) < 0.65 * d_k.size:
                break
            med = float(np.median(fin))
            sig = max(1.4826 * float(np.median(np.abs(fin - med))), 1.0)
            diffs_n1.append((d_k - med) / sig)
            refs_n1_at_n1.append((ref_k - float(np.nanmedian(ref_k))) / max(1.4826 * float(np.nanmedian(np.abs(ref_k - np.nanmedian(ref_k)))), 1.0))
            mjds_exact.append(mjd_e)
        if len(diffs_n1) < 3:
            continue

        # Cosmic-ray-free median stack of the 3 shifted Night-1 diffs
        valid_mask = np.isfinite(diffs_n1[0]) & np.isfinite(diffs_n1[1]) & np.isfinite(diffs_n1[2])
        if np.sum(valid_mask) < 0.60 * valid_mask.size:
            continue
        stack_med = np.median(np.stack([np.where(valid_mask, d, 0.0) for d in diffs_n1], axis=0), axis=0)
        off1_med = np.median(np.stack([np.where(valid_mask, r, 0.0) for r in refs_n1_at_n1], axis=0), axis=0)
        sm = gaussian_filter(stack_med, sigma=1.4)
        fin_s = sm[valid_mask]
        med_s = float(np.median(fin_s))
        sig_s = max(1.4826 * float(np.median(np.abs(fin_s - med_s))), 0.15)
        snr_map = np.where(valid_mask, (sm - med_s) / sig_s, 0.0)

        # Build Night-2 diff at (ra3, dec3) using exposure-scaled Night-1 median as OFF!
        ti2 = min(range(len(tiles)), key=lambda k: math.hypot((tiles[k][1] - ra3) * cos_m, tiles[k][2] - dec3))
        p_n2b = CUT_DIR / f"{exps[3][0]}_tile{ti2:02d}.fits"
        if not p_n2b.exists():
            continue
        b2b = load_best_hdu(p_n2b, ra3, dec3)
        if b2b is None:
            continue
        sh2b, mjd2b = get_local_shift(ti2, exps[3][0], b2b[0], b2b[1], b2b[2], b2b[3], ra3, dec3)
        if sh2b is None:
            continue
        st_n2 = resample_gaia_registered(b2b[0], b2b[3], sh2b[0], sh2b[1], ra3, dec3, half_px=H, scale_as=0.187) * scale_n2_to_n1
        refs_n2 = []
        for k_e in range(3):
            p_f = CUT_DIR / f"{exps[k_e][0]}_tile{ti2:02d}.fits"
            if not p_f.exists():
                continue
            bk = load_best_hdu(p_f, ra3, dec3)
            if bk is None:
                continue
            shk, _ = get_local_shift(ti2, exps[k_e][0], bk[0], bk[1], bk[2], bk[3], ra3, dec3)
            if shk is None:
                continue
            refs_n2.append(resample_gaia_registered(bk[0], bk[3], shk[0], shk[1], ra3, dec3, half_px=H, scale_as=0.187))
        if len(refs_n2) < 2:
            continue
        off_n2 = np.nanmedian(np.stack(refs_n2, axis=0), axis=0)
        valid2 = np.isfinite(st_n2) & np.isfinite(off_n2)
        if np.sum(valid2) < 0.60 * valid2.size:
            continue
        diff_n2 = np.where(valid2, st_n2 - off_n2, 0.0)
        sm2 = gaussian_filter(diff_n2, sigma=1.4)
        fin2 = sm2[valid2]
        med2 = float(np.median(fin2))
        sig2 = max(1.4826 * float(np.median(np.abs(fin2 - med2))), 1.0)
        snr2_map = np.where(valid2, (sm2 - med2) / sig2, 0.0)
        off2_sig = max(1.4826 * float(np.median(np.abs(off_n2[valid2] - np.median(off_n2[valid2])))), 1.0)
        off2_snr = np.where(valid2, (off_n2 - float(np.median(off_n2[valid2]))) / off2_sig, 0.0)

        # Clean transient-only peaks: 4.5 <= N1_stack <= 35, ZERO bright stationary star underneath!
        loc = (snr_map == maximum_filter(snr_map, size=9)) & (snr_map >= 4.5) & (snr_map <= 35.0)
        loc[:14, :] = loc[-14:, :] = loc[:, :14] = loc[:, -14:] = False
        pys, pxs = np.nonzero(loc)
        for py, px in zip(pys.tolist(), pxs.tolist()):
            # Reject stationary star residuals in Night-1 OFF (Night-2 image at Night-1 pos)!
            if float(np.max(np.abs(off1_med[py - 3 : py + 4, px - 3 : px + 4]))) > 4.0:
                continue
            # Require individual Night-1 frames to be positive (kills cosmic rays & single-frame glitches!)
            ind_n1 = [float(np.max(df[py - 2 : py + 3, px - 2 : px + 3])) for df in diffs_n1]
            if sum(v >= 2.0 for v in ind_n1) < 2:
                continue
            # Check Night-2 detection within +-10 px (+-1.9") of predicted Night-2 pixel!
            y0b, y1b = max(4, py - 10), min(2 * H - 4, py + 11)
            x0b, x1b = max(4, px - 10), min(2 * H - 4, px + 11)
            box2 = snr2_map[y0b:y1b, x0b:x1b]
            iy2, ix2 = np.unravel_index(int(np.argmax(box2)), box2.shape)
            s2_pk = float(box2[iy2, ix2])
            if not (3.8 <= s2_pk <= 35.0):
                continue
            py2, px2 = y0b + iy2, x0b + ix2
            # Reject stationary star underneath Night-2 spot!
            if float(np.max(np.abs(off2_snr[py2 - 3 : py2 + 4, px2 - 3 : px2 + 4]))) > 4.0:
                continue

            ra_c0 = (ra0 - ((px - H) * 0.187 / 3600.0) / cos_m) % 360.0
            dec_c0 = dec0 + ((py - H) * 0.187 / 3600.0)
            ra_c3 = (ra3 - ((px2 - H) * 0.187 / 3600.0) / cos_m) % 360.0
            dec_c3 = dec3 + ((py2 - H) * 0.187 / 3600.0)

            d_cand = disc_dets + [
                Detection(mjd_utc=mjds_exact[0], ra_deg=ra_c0, dec_deg=dec_c0, sigma_arcsec=0.10, obs_code="T14", mag=24.5, band="Sr", exp_id="1735986"),
                Detection(mjd_utc=mjd2b, ra_deg=ra_c3, dec_deg=dec_c3, sigma_arcsec=0.10, obs_code="T14", mag=24.5, band="Sr", exp_id="1736178"),
            ]
            jfit = fit_nbody_orbit(d_cand, r_init_au=48.2, perturbers=pert)
            j_rms = float(jfit.get("rms_total_arcsec", 99.0)) if jfit.get("success") else 99.0
            el_j = jfit.get("elements_helio", {}) if jfit.get("success") else {}
            if j_rms <= 0.20:
                # Deduplicate within 2"
                dup = any(
                    math.hypot((ra_c0 - c["ra_n1"]) * cos_m * 3600.0, (dec_c0 - c["dec_n1"]) * 3600.0) < 2.0
                    for c in raw_cands
                )
                if dup:
                    continue
                rec = {
                    "s_deg": round(s_cl, 4),
                    "snr_n1_stack": round(float(snr_map[py, px]), 2),
                    "ind_n1_peaks": [round(v, 2) for v in ind_n1],
                    "snr_n2": round(s2_pk, 2),
                    "ra_n1": round(ra_c0, 7),
                    "dec_n1": round(dec_c0, 7),
                    "ra_n2": round(ra_c3, 7),
                    "dec_n2": round(dec_c3, 7),
                    "joint_rms_as": round(j_rms, 4),
                    "max_res_as": round(float(jfit.get("max_resid_arcsec", 99.0)), 4),
                    "a_au": round(float(el_j.get("a_au", 0)), 4),
                    "q_au": round(float(el_j.get("q_au", 0)), 4),
                    "e": round(float(el_j.get("e", 0)), 5),
                    "i_deg": round(float(el_j.get("i_deg", 0)), 4),
                    "tile_n1": ti,
                    "tile_n2": ti2,
                    "mjds_n1": mjds_exact,
                    "mjd_n2": mjd2b,
                }
                raw_cands.append(rec)
                print(
                    f"  [CLEAN CAND!] s={s_cl:.4f} N1={rec['snr_n1_stack']}s (ind={rec['ind_n1_peaks']}) N2={s2_pk:.1f}s | "
                    f"joint_RMS={j_rms:.4f}\" (max={rec['max_res_as']:.3f}\") | "
                    f"a={rec['a_au']:.3f} q={rec['q_au']:.3f} e={rec['e']:.4f} i={rec['i_deg']:.3f} | "
                    f"pos1=({ra_c0:.6f},{dec_c0:+.6f})",
                    flush=True,
                )

    raw_cands.sort(key=lambda x: (-min(x["snr_n1_stack"], x["snr_n2"]), x["joint_rms_as"]))
    (OUT_DIR / "lsdd007_2014_clean_candidates.json").write_text(json.dumps(raw_cands, indent=2) + "\n")
    print(f"\nSCAN COMPLETE! Clean zero-OFF 4-frame LOV candidates: {len(raw_cands)}", flush=True)

    # Render diagnostic 4-exposure ON | OFF | DIFF PNG for top 3 candidates!
    for idx_c, cand in enumerate(raw_cands[:3]):
        fig, axes = plt.subplots(4, 3, figsize=(9.5, 9.2), dpi=150)
        ti1, ti2 = cand["tile_n1"], cand["tile_n2"]
        # Predict exact position on all 4 exposures via joint orbit
        d4 = disc_dets + [
            Detection(mjd_utc=cand["mjds_n1"][0], ra_deg=cand["ra_n1"], dec_deg=cand["dec_n1"], sigma_arcsec=0.10, obs_code="T14", mag=24.5, band="Sr", exp_id="1735986"),
            Detection(mjd_utc=cand["mjd_n2"], ra_deg=cand["ra_n2"], dec_deg=cand["dec_n2"], sigma_arcsec=0.10, obs_code="T14", mag=24.5, band="Sr", exp_id="1736178"),
        ]
        jf = fit_nbody_orbit(d4, r_init_au=48.2, perturbers=pert)
        m4 = np.array(cand["mjds_n1"] + [cand["mjd_n2"]], dtype=float)
        ob_c, _ = observer_barycentric_au(m4, ["T14"] * 4)
        rp4, dp4, _ = predict_astrometry_nbody(np.array(jf["state_bary_au_aud"]), float(jf["jd_tdb_0"]), m4, ob_c, pert)
        for ri in range(4):
            oid = exps[ri][0]
            ti_u = ti1 if ri < 3 else ti2
            r_p, d_p = float(rp4[ri]), float(dp4[ri])
            bo = load_best_hdu(CUT_DIR / f"{oid}_tile{ti_u:02d}.fits", r_p, d_p)
            sh, _ = get_local_shift(ti_u, oid, bo[0], bo[1], bo[2], bo[3], r_p, d_p)
            on_s = resample_gaia_registered(bo[0], bo[3], sh[0], sh[1], r_p, d_p, half_px=30, scale_as=0.187)
            if ri == 3:
                on_s = on_s * scale_n2_to_n1
                # OFF = median of N1 frames
                offs = []
                for kk in range(3):
                    bk = load_best_hdu(CUT_DIR / f"{exps[kk][0]}_tile{ti_u:02d}.fits", r_p, d_p)
                    shk, _ = get_local_shift(ti_u, exps[kk][0], bk[0], bk[1], bk[2], bk[3], r_p, d_p)
                    offs.append(resample_gaia_registered(bk[0], bk[3], shk[0], shk[1], r_p, d_p, half_px=30, scale_as=0.187))
                off_s = np.nanmedian(np.stack(offs, axis=0), axis=0)
            else:
                bk = load_best_hdu(CUT_DIR / f"{exps[3][0]}_tile{ti_u:02d}.fits", r_p, d_p)
                shk, _ = get_local_shift(ti_u, exps[3][0], bk[0], bk[1], bk[2], bk[3], r_p, d_p)
                off_s = resample_gaia_registered(bk[0], bk[3], shk[0], shk[1], r_p, d_p, half_px=30, scale_as=0.187) * scale_n2_to_n1
            dif_s = on_s - off_s
            _, _, _, s_on, _ = measure_stamp_psf(on_s, r_ap=3.5, search_r=3)
            _, _, _, s_off, _ = measure_stamp_psf(off_s, r_ap=3.5, search_r=2)
            _, _, _, s_df, _ = measure_stamp_psf(dif_s, r_ap=3.5, search_r=3)
            for cj, (im, tt) in enumerate([(on_s, f"{oid} ON ({s_on:.1f}σ)"), (off_s, f"OFF ({s_off:+.1f}σ)"), (dif_s, f"DIFF ({s_df:.1f}σ)")]):
                ax = axes[ri, cj]
                sub = im[10:51, 10:51]
                fin = sub[np.isfinite(sub)]
                med = float(np.median(fin)) if len(fin) else 0.0
                mad = max(1.4826 * float(np.median(np.abs(fin - med))), 1e-3) if len(fin) else 1.0
                ax.imshow(np.where(np.isfinite(sub), sub, med), origin="lower", cmap="gray_r", vmin=med - 2.5 * mad, vmax=med + 7.5 * mad)
                c0 = 20
                for xs, ys in [([c0 - 8, c0 - 3], [c0, c0]), ([c0 + 3, c0 + 8], [c0, c0]), ([c0, c0], [c0 - 8, c0 - 3]), ([c0, c0], [c0 + 3, c0 + 8])]:
                    ax.plot(xs, ys, color="#ef4444", lw=1.0)
                ax.set_title(tt, fontsize=8.5)
                ax.set_xticks([])
                ax.set_yticks([])
        fig.suptitle(
            f"LSDD007 2014 Cand #{idx_c+1}: a={cand['a_au']:.3f} q={cand['q_au']:.3f} e={cand['e']:.4f} i={cand['i_deg']:.3f} | RMS={cand['joint_rms_as']:.4f}\"",
            fontsize=9.5,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(OUT_DIR / f"lsdd007_2014_cand_{idx_c+1}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved {OUT_DIR / f'lsdd007_2014_cand_{idx_c+1}.png'}", flush=True)


if __name__ == "__main__":
    main()
