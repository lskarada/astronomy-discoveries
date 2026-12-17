#!/usr/bin/env python3
"""Generate publication-grade summary figures for the four 09BT04 CFHT T14 KBO discoveries (LSDD004-LSDD007):
  1. fig_09bt04_orbits_and_residuals.png (8-panel: 30-day 6-night N-body sky tracks & sub-0.10" O-C residuals)
  2. LSDD004..LSDD007_6night_mosaic.png (clean 6-night best-exposure ON | OFF | DIFF mosaics for web dossiers)
Copies all publication figures and full diff grids into the conversation artifact directory."""

import json
import math
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS

from solar_system.cfht_gold_vetter import (
    exact_shutter_midpoint_utc,
    fit_cutout_gaia_poly,
    load_best_hdu,
    resample_gaia_registered,
)
from solar_system.orbit_math import (
    build_perturber_interpolator,
    observer_barycentric_au,
    predict_astrometry_nbody,
)

ASTRO = Path("/Users/lskarada/Lance/Research/Personal/astronomy")
RES = ASTRO / "results/solar_system/cfht_deep_hunt"
ART = Path("/Users/lskarada/.gemini/antigravity/brain/9365caec-de40-40fa-a617-94b05169f630")

TARGETS = [
    ("C001", "LSDD004", "#2563eb", "on_wide16"),
    ("C002", "LSDD005", "#059669", "on_wide18"),
    ("C003", "LSDD006", "#d97706", "on_wide18"),
    ("C004", "LSDD007", "#dc2626", "on_wide16"),
]


def make_orbits_and_residuals_figure() -> Path:
    plt.rcParams.update({"font.size": 9.0, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(2, 4, figsize=(17.5, 8.2), dpi=170)

    refit = json.loads((RES / "LSDD004_007_FINAL_OFFLINE_REFIT.json").read_text())

    for col, (tag, trk, color, _) in enumerate(TARGETS):
        cdir = RES / f"EV_CFHT_RA029_Decp170_2010_r_{tag}"
        g = json.loads((cdir / f"{trk}_GOLD_summary.json").read_text())
        obs = g["observations"]
        orb = g["orbit_bound_vr0"]
        el = orb["elements_helio"]
        lono = refit.get(trk, {}).get("lono", {})

        mjds = np.array([o["mjd_mid"] for o in obs], dtype=float)
        ras = np.array([o["ra_final"] for o in obs], dtype=float)
        decs = np.array([o["dec_final"] for o in obs], dtype=float)
        rra = np.array(orb["residuals_ra_arcsec"], dtype=float)
        rdc = np.array(orb["residuals_dec_arcsec"], dtype=float)
        sigs = np.array([o["rms_ra"] for o in obs], dtype=float)

        st0 = np.array(orb["state_bary_au_aud"], dtype=float)
        jd0 = float(orb["jd_tdb_0"])
        pert = build_perturber_interpolator(jd0 - 40.0, jd0 + 40.0)
        m_curve = np.linspace(mjds[0] - 0.5, mjds[-1] + 0.5, 160)
        ob_c, _ = observer_barycentric_au(m_curve, ["T14"] * len(m_curve))
        rc, dc, _ = predict_astrometry_nbody(st0, jd0, m_curve, ob_c, pert)

        # Top panel: 30-day sky arc (RA reversed East-left)
        ax = axes[0, col]
        ax.plot(rc, dc, color=color, lw=1.6, alpha=0.85, label="8-planet N-body (T14)")
        ax.scatter(ras, decs, color=color, s=26, zorder=5, edgecolors="white", lw=0.4)
        ax.invert_xaxis()
        ax.set_title(
            f"{trk} — r = {el['r_au']:.2f} AU, i = {el['i_deg']:.2f}°\n"
            f"{len(obs)} obs / {g['n_nights']} nights ({g['arc_days']:.1f} d) · H_r = {orb['H_mag_approx']:.2f}",
            fontsize=9.2,
            fontweight="bold",
        )
        ax.set_xlabel("RA (deg, ICRS Gaia DR3)")
        if col == 0:
            ax.set_ylabel("Dec (deg, ICRS Gaia DR3)")
        ax.text(
            0.04, 0.06,
            f"2009-12-13 → 2010-01-12\nD ≈ {orb['diameter_km_range_p04_p20'][0]:.0f}–{orb['diameter_km_range_p04_p20'][1]:.0f} km",
            transform=ax.transAxes,
            fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#d1d5db", alpha=0.9),
        )

        # Bottom panel: O-C residuals across 30 days
        ax2 = axes[1, col]
        dt = mjds - mjds[0]
        ax2.axhline(0.0, color="#6b7280", lw=0.9, ls="--")
        ax2.errorbar(dt, rra, yerr=sigs, fmt="o", ms=3.8, color=color, alpha=0.85, lw=0.8, label="ΔRA cosδ")
        ax2.errorbar(dt + 0.18, rdc, yerr=sigs, fmt="s", ms=3.5, color="#111827", alpha=0.72, lw=0.8, label="ΔDec")
        lim = max(0.22, float(np.max(np.abs(np.concatenate([rra, rdc])))) * 1.45)
        ax2.set_ylim(-lim, lim)
        lono_str = f"LONO int={lono.get('interior_median_as', 0):.3f}\"" if lono else ""
        ax2.set_title(
            f"RMS = {orb['rms_total_arcsec']:.4f}\" (χ²/ν = {orb['rchi2']:.2f}) · {lono_str}",
            fontsize=8.6,
        )
        ax2.set_xlabel("Days since 2009-12-13 UT")
        if col == 0:
            ax2.set_ylabel("O − C Residual (arcsec)")
            ax2.legend(loc="upper right", fontsize=7.5, framealpha=0.9)

    fig.suptitle(
        "Four Previously Uncatalogued Kuiper Belt Objects Discovered in CFHT 3.6m (T14) Program 09BT04 (GRB 091208B Field)",
        fontsize=11.5,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = RES / "fig_09bt04_orbits_and_residuals.png"
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out, ART / out.name)
    print(f"Saved {out}")
    return out


def make_6night_mosaics() -> None:
    gaia_df = pd.read_parquet(ASTRO / "data/solar_system/cfht_deep/gaia_EV_CFHT_RA029_Decp170_2010_r.parquet")

    for tag, trk, _, wtag in TARGETS:
        cdir = RES / f"EV_CFHT_RA029_Decp170_2010_r_{tag}"
        cut_dir = cdir / "soda_cutouts"
        g = json.loads((cdir / f"{trk}_GOLD_summary.json").read_text())
        obs = g["observations"]
        orb = g["orbit_bound_vr0"]
        el = orb["elements_helio"]

        # Pick highest-SNR unblended (or best overall) exposure per night (6 nights)
        by_n: dict[int, list[dict]] = {}
        for o in obs:
            by_n.setdefault(int(o["night"]), []).append(o)
        chosen = []
        for nk in sorted(by_n.keys()):
            cands = by_n[nk]
            clean = [c for c in cands if "I" not in str(c.get("ades_notes", ""))]
            pool = clean if clean else cands
            chosen.append(max(pool, key=lambda c: float(c["snr_diff"])))

        # Cache per-(oid, ext) Gaia cubic plates
        mod_cache: dict[tuple[str, str], tuple | None] = {}

        def _get_shift(oid_x: str, ext_x: str, ra_t: float, dec_t: float):
            key = (oid_x, ext_x)
            if key not in mod_cache:
                pw = cut_dir / f"{oid_x}_{wtag}.fits"
                mod_cache[key] = None
                if pw.exists():
                    with fits.open(pw) as hdul:
                        h0 = hdul[0].header
                        mjd_w, _, _ = exact_shutter_midpoint_utc(h0, fallback_mjd=float(h0.get("MJD-OBS") or 55200.0))
                        for h in hdul:
                            if h.data is not None and h.data.ndim == 2 and str(h.header.get("EXTNAME") or "") == ext_x and min(h.data.shape) >= 250:
                                wcs_w = WCS(h.header)
                                p2i, ng, rg, og = fit_cutout_gaia_poly(h.data.astype(float), wcs_w, mjd_w, gaia_df)
                                if ng >= 6:
                                    mod_cache[key] = (p2i, wcs_w)
                                break
            mod = mod_cache[key]
            if mod is None:
                return None
            p2i_m, wcs_m = mod
            cos_t = max(math.cos(math.radians(dec_t)), 0.1)
            r_cur, d_cur = ra_t, dec_t
            dra_l = ddc_l = 0.0
            for _ in range(3):
                xp, yp = map(float, wcs_m.all_world2pix(r_cur, d_cur, 0))
                ri, di = p2i_m(xp, yp)
                rw, dw = map(float, wcs_m.all_pix2world(xp, yp, 0))
                dra_l = (((ri - rw + 180.0) % 360.0) - 180.0) * cos_t * 3600.0
                ddc_l = (di - dw) * 3600.0
                r_cur = (ra_t - (dra_l / 3600.0) / cos_t) % 360.0
                d_cur = dec_t - ddc_l / 3600.0
            return (dra_l, ddc_l) if (abs(dra_l) < 35.0 and abs(ddc_l) < 35.0) else None

        n_rows = len(chosen)
        fig, axes = plt.subplots(n_rows, 3, figsize=(10.2, 2.35 * n_rows), dpi=160)
        if n_rows == 1:
            axes = axes[None, :]

        for ri, o in enumerate(chosen):
            oid = str(o["obs_id"])
            nk = int(o["night"])
            rp, dp = float(o["ra_final"]), float(o["dec_final"])
            pw = cut_dir / f"{oid}_{wtag}.fits"
            b = load_best_hdu(pw, rp, dp)
            assert b is not None
            arr, hdr, _, wcs, _, _, _ = b
            ext_on = str(hdr.get("EXTNAME") or "")
            sh_on = _get_shift(oid, ext_on, rp, dp) or (0.0, 0.0)
            on_st = resample_gaia_registered(arr, wcs, sh_on[0], sh_on[1], rp, dp, half_px=40, scale_as=0.187)

            cos_t = max(math.cos(math.radians(dp)), 0.1)
            off_sts = []
            # Prefer other-night wide ON cutouts where target moved >= 4.0" away on a Gaia-solved CCD
            others_m = sorted(
                [
                    oo for oo in obs
                    if abs(int(oo["night"]) - nk) >= 1
                    and math.hypot((((float(oo["ra_final"]) - rp + 180.0) % 360.0) - 180.0) * cos_t * 3600.0, (float(oo["dec_final"]) - dp) * 3600.0) >= 4.0
                ],
                key=lambda oo: abs(int(oo["night"]) - nk),
            )
            for oo in others_m[:12]:
                oid_o = str(oo["obs_id"])
                pw_o = cut_dir / f"{oid_o}_{wtag}.fits"
                if not pw_o.exists():
                    continue
                bo = load_best_hdu(pw_o, rp, dp)
                if bo is None:
                    continue
                ext_o = str(bo[1].get("EXTNAME") or "")
                sh_o = _get_shift(oid_o, ext_o, rp, dp)
                if sh_o is None:
                    continue
                sto = resample_gaia_registered(bo[0], bo[3], sh_o[0], sh_o[1], rp, dp, half_px=40, scale_as=0.187)
                if np.sum(np.isfinite(sto)) > 0.80 * sto.size:
                    off_sts.append(sto)
                    if len(off_sts) >= 8:
                        break
            if len(off_sts) < 3:
                for po in sorted(cut_dir.glob(f"*_off_n{nk}.fits")):
                    oid_o = po.name.split("_")[0]
                    bo = load_best_hdu(po, rp, dp)
                    if bo is None:
                        continue
                    ext_o = str(bo[1].get("EXTNAME") or "")
                    sh_o = _get_shift(oid_o, ext_o, rp, dp)
                    if sh_o is None:
                        continue
                    sto = resample_gaia_registered(bo[0], bo[3], sh_o[0], sh_o[1], rp, dp, half_px=40, scale_as=0.187)
                    if np.sum(np.isfinite(sto)) > 0.80 * sto.size:
                        off_sts.append(sto)
            off_med = np.nanmedian(np.stack(off_sts, axis=0), axis=0) if off_sts else np.zeros_like(on_st)
            diff_st = on_st - off_med

            for cj, (im_p, ttl) in enumerate([
                (on_st, f"Night {ri+1}: {oid} ON ({o['obs_time_iso'][:16]}Z)\nSNR={o['snr_on']:.1f}σ · Sr={o['mag_ab']:.2f}"),
                (off_med, f"Gaia-Reg OFF Stack ({len(off_sts)} frames)\nOFF={o['snr_off']:+.1f}σ"),
                (diff_st, f"ON − OFF Difference\nDIFF={o['snr_diff']:.1f}σ · FWHM={o['fwhm_as']:.2f}\""),
            ]):
                ax = axes[ri, cj]
                sub_v = im_p[15:66, 15:66]
                fin = sub_v[np.isfinite(sub_v)]
                med = float(np.median(fin)) if len(fin) else 0.0
                mad = max(1.4826 * float(np.median(np.abs(fin - med))), 1e-3) if len(fin) else 1.0
                ax.imshow(np.where(np.isfinite(sub_v), sub_v, med), origin="lower", cmap="gray_r", vmin=med - 2.5 * mad, vmax=med + 8.0 * mad)
                c0 = 25
                for xs, ys in [([c0 - 9, c0 - 4], [c0, c0]), ([c0 + 4, c0 + 9], [c0, c0]), ([c0, c0], [c0 - 9, c0 - 4]), ([c0, c0], [c0 + 4, c0 + 9])]:
                    ax.plot(xs, ys, color="#ef4444", lw=1.1)
                ax.set_title(ttl, fontsize=8.3)
                ax.set_xticks([])
                ax.set_yticks([])

        fig.suptitle(
            f"{trk} — 6-Night Best-Exposure Gaia-Registered Proof ({g['n_exposures']} total obs, {g['arc_days']:.1f} d, r={el['r_au']:.2f} AU, i={el['i_deg']:.2f}°, RMS={orb['rms_total_arcsec']:.4f}\")",
            fontsize=10.0,
            fontweight="bold",
            y=0.995,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.975])
        out = cdir / f"{trk}_6night_mosaic.png"
        fig.savefig(out, dpi=160, bbox_inches="tight")
        plt.close(fig)
        shutil.copy2(out, ART / out.name)
        # Also copy the full diff grid into artifacts
        full_grid = Path(g["diff_grid_png"])
        if full_grid.exists():
            shutil.copy2(full_grid, ART / full_grid.name)
        print(f"Saved {out}")


if __name__ == "__main__":
    make_orbits_and_residuals_figure()
    make_6night_mosaics()
