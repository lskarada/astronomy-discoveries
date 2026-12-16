#!/usr/bin/env python3
"""Generate publication-grade figures & animated blink GIFs for LSDD002 (11 obs) and LSDD003 (14 obs):
  1. fig_ddlc3_orbits_and_residuals.png (6-panel: sky loops, residuals, outer Solar System map, distance chi2 rejection)
  2. fig_ddlc3_night1_motion.png (fixed-sky 2-hour Night-1 motion proof for both KBOs — unmistakable visual proof!)
  3. LSDD002_blink.gif and LSDD003_blink.gif (Gaia-registered fixed-sky blink animations)
Copies final figures into the conversation artifact directory for embedding."""

import json
import math
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.time import Time
from PIL import Image, ImageDraw
from scipy.optimize import least_squares

from solar_system import DATA_DIR, RESULTS_DIR
from solar_system.orbit_math import (
    build_perturber_interpolator,
    observer_barycentric_au,
    predict_astrometry_nbody,
    state_to_keplerian_elements,
)

sys.path.insert(0, "/Users/lskarada/.gemini/antigravity/brain/9365caec-de40-40fa-a617-94b05169f630/scratch")
from fix_ddlc3_referee_items import exact_shutter_midpoint_utc, fit_cutout_gaia_poly, resample_gaia_registered
from verify_ddlc3_c002_pixels import load_best_hdu

ART_DIR = Path("/Users/lskarada/.gemini/antigravity/brain/9365caec-de40-40fa-a617-94b05169f630")
BASE_DIR = RESULTS_DIR / "cfht_deep_hunt"


def fit_bound_and_grid(summary_path: Path, r_guess: float):
    d = json.loads(summary_path.read_text())
    obs = d["observations"]
    mjds = np.array([r["mjd_mid"] for r in obs], dtype=float)
    ras = np.array([r["ra_final"] for r in obs], dtype=float)
    decs = np.array([r["dec_final"] for r in obs], dtype=float)
    sigs = np.array([r["rms_ra"] for r in obs], dtype=float)
    obs_bary, sun_bary = observer_barycentric_au(mjds, ["568"] * len(obs))
    cos_d = np.cos(np.deg2rad(decs))
    i_ref = len(obs) // 2
    jd_ref = float(Time(mjds[i_ref], format="mjd", scale="utc").tdb.jd)
    u_ref = np.array([
        math.cos(math.radians(decs[i_ref])) * math.cos(math.radians(ras[i_ref])),
        math.cos(math.radians(decs[i_ref])) * math.sin(math.radians(ras[i_ref])),
        math.sin(math.radians(decs[i_ref])),
    ])
    e_ra = np.array([-math.sin(math.radians(ras[i_ref])), math.cos(math.radians(ras[i_ref])), 0.0])
    e_dec = np.cross(u_ref, e_ra)
    e_dec /= np.linalg.norm(e_dec)
    pert = build_perturber_interpolator(jd_ref - 40.0, jd_ref + 40.0)

    def res_vr0(p):
        rho, dr, dd, vra, vdec = p
        pos = obs_bary[i_ref] + rho * (u_ref + dr * e_ra + dd * e_dec)
        vel = vra * e_ra + vdec * e_dec
        rp, dp, _ = predict_astrometry_nbody(np.concatenate([pos, vel]), jd_ref, mjds, obs_bary, pert)
        return np.concatenate([(((rp - ras + 180) % 360) - 180) * 3600 * cos_d / sigs, (dp - decs) * 3600 / sigs])

    sol = least_squares(res_vr0, [r_guess, 0.0, 0.0, 0.002, -0.0005], max_nfev=300)
    rho, dr, dd, vra, vdec = sol.x
    pos0 = obs_bary[i_ref] + rho * (u_ref + dr * e_ra + dd * e_dec)
    vel0 = vra * e_ra + vdec * e_dec
    st0 = np.concatenate([pos0, vel0])
    rp, dp, _ = predict_astrometry_nbody(st0, jd_ref, mjds, obs_bary, pert)
    rra = (((rp - ras + 180) % 360) - 180) * 3600 * cos_d
    rdc = (dp - decs) * 3600

    # Smooth 21-day sky curve
    m_curve = np.linspace(mjds[0] - 0.5, mjds[-1] + 0.5, 200)
    ob_c, _ = observer_barycentric_au(m_curve, ["568"] * len(m_curve))
    rc, dc, _ = predict_astrometry_nbody(st0, jd_ref, m_curve, ob_c, pert)

    # Distance-grid RMS profile (fixing rho across 2.5 .. 90 AU)
    r_grid = np.array([2.5, 5.2, 10.0, 15.0, 20.0, 25.0, 30.0, 33.0, 35.0, 36.4, 38.0, 39.6, 42.0, 45.0, 50.0, 60.0, 80.0])
    rms_grid = []
    for r_fix in r_grid:
        def res_r(p):
            dr_, dd_, vra_, vdec_ = p
            pos_ = obs_bary[i_ref] + r_fix * (u_ref + dr_ * e_ra + dd_ * e_dec)
            vel_ = vra_ * e_ra + vdec_ * e_dec
            rp_, dp_, _ = predict_astrometry_nbody(np.concatenate([pos_, vel_]), jd_ref, mjds, obs_bary, pert)
            return np.concatenate([(((rp_ - ras + 180) % 360) - 180) * 3600 * cos_d / sigs, (dp_ - decs) * 3600 / sigs])
        sr = least_squares(res_r, [0.0, 0.0, vra * (r_fix / rho), vdec * (r_fix / rho)], max_nfev=120)
        dr_, dd_, vra_, vdec_ = sr.x
        pos_ = obs_bary[i_ref] + r_fix * (u_ref + dr_ * e_ra + dd_ * e_dec)
        vel_ = vra_ * e_ra + vdec_ * e_dec
        rp_, dp_, _ = predict_astrometry_nbody(np.concatenate([pos_, vel_]), jd_ref, mjds, obs_bary, pert)
        rr_ = (((rp_ - ras + 180) % 360) - 180) * 3600 * cos_d
        rd_ = (dp_ - decs) * 3600
        rms_grid.append(float(np.sqrt(np.mean(rr_**2 + rd_**2))))

    # Ecliptic (x_ecl, y_ecl, z_ecl) of object at discovery
    eps = math.radians(23.4392911)
    R_ecl = np.array([[1, 0, 0], [0, math.cos(eps), math.sin(eps)], [0, -math.sin(eps), math.cos(eps)]])
    pos_hel = pos0 - sun_bary[i_ref]
    pos_ecl = R_ecl @ pos_hel

    return {
        "d": d, "mjds": mjds, "ras": ras, "decs": decs, "sigs": sigs,
        "rra": rra, "rdc": rdc, "rc": rc, "dc": dc,
        "r_grid": r_grid, "rms_grid": np.array(rms_grid),
        "pos_ecl": pos_ecl, "el": d["elements_bound_vr0"],
    }


def make_six_panel_figure(f2: dict, f3: dict) -> Path:
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=170)

    for col, (fx, trk, col_hex) in enumerate([(f2, "LSDD002", "#2563eb"), (f3, "LSDD003", "#dc2626")]):
        d = fx["d"]
        el = fx["el"]
        # Top: Sky-plane quadrature loop
        ax = axes[0, col]
        ra0, dec0 = float(np.mean(fx["ras"])), float(np.mean(fx["decs"]))
        cos_d = math.cos(math.radians(dec0))
        xc = (fx["rc"] - ra0) * cos_d * 3600.0
        yc = (fx["dc"] - dec0) * 3600.0
        xo = (fx["ras"] - ra0) * cos_d * 3600.0
        yo = (fx["decs"] - dec0) * 3600.0

        ax.plot(xc, yc, color=col_hex, lw=2.0, alpha=0.85, label="8-planet N-body orbit")
        ax.scatter(xo, yo, c=fx["mjds"] - fx["mjds"][0], cmap="viridis", s=55, edgecolor="k", lw=0.7, zorder=5)
        # Annotate first and last nights
        ax.annotate("Apr 20\n(Night 1)", (xo[0], yo[0]), xytext=(10, -24 if col == 0 else 12), textcoords="offset points",
                    fontsize=8.2, fontweight="bold", arrowprops=dict(arrowstyle="->", color="#334155", lw=0.8))
        # Quadrature stationary turnaround near May 5
        idx_n2 = int(np.argmin(xo))
        ax.annotate("May 5\n(Stationary)", (xo[idx_n2], yo[idx_n2]), xytext=(-66, -24 if col == 0 else -30), textcoords="offset points",
                    fontsize=8.0, color="#475569", arrowprops=dict(arrowstyle="->", color="#64748b", lw=0.8))
        ax.annotate("May 11\n(Night 5)", (xo[-1], yo[-1]), xytext=(-56, -24) if col == 0 else (10, -28), textcoords="offset points",
                    fontsize=8.2, fontweight="bold", arrowprops=dict(arrowstyle="->", color="#334155", lw=0.8))
        ax.invert_xaxis()  # East left
        ax.set_xlabel("ΔRA cos δ (arcsec, East left)")
        ax.set_ylabel("ΔDec (arcsec, North up)")
        ax.set_title(
            f"{trk} — Quadrature Sky Track ({d['n_obs']} obs, 5 nights, {d['arc_days']:.2f} d)\n"
            f"r = {el['r_au']:.2f} AU, i = {el['i_deg']:.2f}°, H_r = {d['H_r']:.2f} (D ≈ {d['diameter_km_p20_p04'][0]:.0f}–{d['diameter_km_p20_p04'][1]:.0f} km)",
            fontsize=9.6, fontweight="bold",
        )
        ax.legend(loc="lower left" if col == 1 else "upper right", fontsize=8.2)

        # Bottom: Astrometric residuals vs day
        axr = axes[1, col]
        days = fx["mjds"] - fx["mjds"][0]
        axr.axhline(0.0, color="#64748b", lw=1.0, ls="--")
        axr.axhspan(-0.10, 0.10, color="#e2e8f0", alpha=0.45, label="±0.10\" band")
        axr.errorbar(days - 0.14, fx["rra"], yerr=fx["sigs"], fmt="o", color=col_hex, ms=5.5, capsize=2.5, label="ΔRA cos δ")
        axr.errorbar(days + 0.14, fx["rdc"], yerr=fx["sigs"], fmt="s", color="#0f766e", ms=5.0, capsize=2.5, label="ΔDec")
        axr.set_ylim(-0.24, 0.24)
        axr.set_xlabel("Days since 2021-04-20 UT")
        axr.set_ylabel("O − C Residual (arcsec)")
        axr.set_title(
            f"{trk} — 8-Planet N-body Astrometric Residuals\n"
            f"Total RMS = {d['rms_total_arcsec']:.3f}\" (max = {d['max_resid_arcsec']:.3f}\"), χ²/ν = {d['rchi2']:.2f}",
            fontsize=9.5, fontweight="bold",
        )
        axr.legend(loc="lower right", ncol=3, fontsize=8.0)

    # Top-Right: Outer Solar System Ecliptic Top-Down View (0–52 AU)
    ax_map = axes[0, 2]
    th = np.linspace(0, 2 * math.pi, 360)
    # Classical Kuiper Belt shaded annulus (39-48 AU)
    ax_map.fill(48.0 * np.cos(th), 48.0 * np.sin(th), color="#cbd5e1", alpha=0.35, zorder=0)
    ax_map.fill(39.0 * np.cos(th), 39.0 * np.sin(th), color="white", alpha=1.0, zorder=1)
    for name_p, a_p, col_p, ls_p in [
        ("Jupiter (5.2 AU)", 5.20, "#d97706", ":"),
        ("Saturn (9.5 AU)", 9.54, "#ca8a04", ":"),
        ("Uranus (19.2 AU)", 19.2, "#0284c7", "--"),
        ("Neptune (30.1 AU)", 30.07, "#1d4ed8", "-"),
    ]:
        ax_map.plot(a_p * np.cos(th), a_p * np.sin(th), color=col_p, ls=ls_p, lw=1.2 if a_p < 25 else 1.8, alpha=0.8, zorder=2)
    ax_map.scatter([0], [0], color="#f59e0b", s=80, edgecolor="k", zorder=6, label="Sun")

    # Plot bound orbit circles/ellipses & discovery positions for LSDD002 & LSDD003
    for fx, trk, col_hex, dy_lbl in [(f2, "LSDD002 (39.6 AU, i=6.5°)", "#2563eb", 7), (f3, "LSDD003 (36.4 AU, i=23.6°)", "#dc2626", -15)]:
        px, py, pz = fx["pos_ecl"]
        r_h = math.hypot(px, py)
        ax_map.plot(r_h * np.cos(th), r_h * np.sin(th), color=col_hex, lw=1.3, ls="-.", alpha=0.65, zorder=3)
        ax_map.scatter([px], [py], color=col_hex, s=95, marker="*", edgecolor="k", lw=0.6, zorder=8, label=trk)
    ax_map.text(0, 43.2, "Classical Kuiper Belt (39–48 AU)", ha="center", va="center", fontsize=8.0, color="#475569", fontweight="bold")
    ax_map.text(24.0, -23.5, "Neptune\n(30.1 AU)", ha="center", va="center", fontsize=7.6, color="#1d4ed8")
    ax_map.set_xlim(-52, 52)
    ax_map.set_ylim(-52, 52)
    ax_map.set_aspect("equal")
    ax_map.set_xlabel("Heliocentric X_ecl (AU)")
    ax_map.set_ylabel("Heliocentric Y_ecl (AU)")
    ax_map.set_title("Outer Solar System Context (Epoch 2021-05-05)\nBoth Discoveries Lie Beyond Neptune", fontsize=9.5, fontweight="bold")
    ax_map.legend(loc="lower left", fontsize=7.5, framealpha=0.92)

    # Bottom-Right: Distance-Grid RMS Rejection Curve (log-y!)
    ax_chi = axes[1, 2]
    ax_chi.semilogy(f2["r_grid"], f2["rms_grid"], "o-", color="#2563eb", lw=2.0, ms=4.5, label="LSDD002 (min @ 39.6 AU)")
    ax_chi.semilogy(f3["r_grid"], f3["rms_grid"], "s-", color="#dc2626", lw=2.0, ms=4.5, label="LSDD003 (min @ 36.4 AU)")
    ax_chi.axhline(0.10, color="#16a34a", lw=1.1, ls="--", label="0.10\" astrometric floor")
    ax_chi.axvline(30.07, color="#1d4ed8", lw=1.0, ls=":", alpha=0.7)
    ax_chi.text(31.2, 115, "Neptune\n(30.1 AU)", fontsize=7.8, color="#1d4ed8")
    ax_chi.text(10.5, 200, "MBA / Trojan\n(>100\" error,\nrejected >1000σ)", fontsize=7.5, color="#475569", ha="left",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cbd5e1", alpha=0.88))
    ax_chi.set_xlim(1, 82)
    ax_chi.set_ylim(0.03, 700)
    ax_chi.set_xlabel("Assumed Geocentric Distance ρ (AU)")
    ax_chi.set_ylabel("Best-Fit 8-Planet N-body RMS (arcsec)")
    ax_chi.set_title("Distance Constraint via Quadrature Parallax\nInner Solar System & Centaurs Rejected >1000σ", fontsize=9.5, fontweight="bold")
    ax_chi.legend(loc="upper right", fontsize=8.0)

    plt.suptitle("Independent Archival Discovery of Two Trans-Neptunian Worlds (LSDD002 & LSDD003) in Public CFHT 3.6m MegaPrime Data (568)", fontsize=12.0, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_p = BASE_DIR / "fig_ddlc3_orbits_and_residuals.png"
    fig.savefig(out_p, dpi=170)
    plt.close(fig)
    shutil.copy2(out_p, ART_DIR / out_p.name)
    print(f"Saved 6-panel discovery figure -> {out_p} (and copied to artifact dir)", flush=True)
    return out_p


def make_night1_motion_and_gifs(gaia_df: pd.DataFrame):
    """Build fixed-sky Night-1 2-hour motion proof panel (unmistakable visual proof!) + animated blink GIFs."""
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 8.2), dpi=165)

    configs = [
        (
            "LSDD002", "CFHT_DDLC3_2021_SOUTH_C002",
            ("2605752", "2021-04-20 06:06 UT"),
            ("2605763", "2021-04-20 08:08 UT (+2.04 h)"),
            142.969217, 15.592985,  # fixed midpoint sky coordinates!
            "1.66\" westward motion in 2.04 h",
        ),
        (
            "LSDD003", "CFHT_DDLC3_2021_SOUTH_C003",
            ("2605752", "2021-04-20 06:06 UT"),
            ("2605762", "2021-04-20 08:02 UT (+1.94 h)"),
            142.545270, 15.427296,  # fixed midpoint sky coordinates!
            "1.57\" WNW motion in 1.94 h (walks away from static star)",
        ),
    ]

    for row_i, (trk, cname, (oid1, lbl1), (oid2, lbl2), ra_mid, dec_mid, motion_txt) in enumerate(configs):
        cdir = BASE_DIR / cname
        cut_dir = cdir / "soda_cutouts"
        summ = json.loads((cdir / f"{trk}_GOLD_summary.json").read_text())
        obs_by_id = {r["obs_id"]: r for r in summ["observations"]}

        stamps = {}
        pos_px = {}
        for oid in (oid1, oid2):
            r = obs_by_id[oid]
            b = load_best_hdu(cut_dir / f"{oid}_on_wide10.fits", r["ra_final"], r["dec_final"])
            arr, hdr, h0, wcs, _, _, _ = b
            mjd, _, _ = exact_shutter_midpoint_utc(h0)
            pr = fit_cutout_gaia_poly(arr, wcs, mjd, gaia_df)
            p2i = pr[0]
            xp, yp = map(float, wcs.all_world2pix(ra_mid, dec_mid, 0))
            ri, di = p2i(xp, yp)
            rw, dw = map(float, wcs.all_pix2world(xp, yp, 0))
            dra = (((ri - rw + 180) % 360) - 180) * math.cos(math.radians(dec_mid)) * 3600.0
            ddc = (di - dw) * 3600.0
            st = resample_gaia_registered(arr, wcs, dra, ddc, ra_mid, dec_mid, half_px=38, scale_as=0.187)
            stamps[oid] = st
            # Pixel coordinates of object in this fixed-sky tangent frame (center = 38, 38)
            cos_d = math.cos(math.radians(dec_mid))
            px_o = 38.0 - ((r["ra_final"] - ra_mid) * cos_d * 3600.0) / 0.187
            py_o = 38.0 + ((r["dec_final"] - dec_mid) * 3600.0) / 0.187
            pos_px[oid] = (px_o, py_o)

        st1, st2 = stamps[oid1], stamps[oid2]
        diff_12 = st2 - st1  # Positive (dark) = Epoch 2 position, Negative (white) = Epoch 1 position!

        for col_j, (im, ttl, is_diff) in enumerate([
            (st1, f"{trk} — Frame 1: {lbl1}\n(Fixed Sky, 14.4\" × 14.4\", N up, E left)", False),
            (st2, f"{trk} — Frame 2: {lbl2}\n({motion_txt})", False),
            (diff_12, f"{trk} — Frame 2 minus Frame 1\n(White = T1, Black = T2; Static Stars Cancel!)", True),
        ]):
            ax = axes[row_i, col_j]
            fin = im[np.isfinite(im)]
            med = float(np.median(fin))
            mad = max(1.4826 * float(np.median(np.abs(fin - med))), 1e-3)
            if is_diff:
                ax.imshow(im, origin="lower", cmap="gray_r", vmin=med - 6.0 * mad, vmax=med + 6.0 * mad, interpolation="nearest")
            else:
                ax.imshow(im, origin="lower", cmap="gray_r", vmin=med - 2.5 * mad, vmax=med + 9.0 * mad, interpolation="nearest")
            # Mark T1 (blue dashed circle) and T2 (red solid circle) in ALL 3 panels!
            x1, y1 = pos_px[oid1]
            x2, y2 = pos_px[oid2]
            c1 = plt.Circle((x1, y1), 5.0, fill=False, edgecolor="#2563eb", lw=1.5, ls="--", label="T1 (06:00 UT)")
            c2 = plt.Circle((x2, y2), 5.0, fill=False, edgecolor="#e11d48", lw=1.6, ls="-", label="T2 (08:08 UT)")
            ax.add_patch(c1)
            ax.add_patch(c2)
            ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#f59e0b", lw=1.5))
            ax.set_title(ttl, fontsize=8.4, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
            if col_j == 0:
                ax.legend(loc="lower right", fontsize=7.6, framealpha=0.9)

        # Save animated 2-frame fixed-sky blink GIF (0.65s per frame!)
        gif_frames = []
        for idx_f, (oid, lbl) in enumerate([(oid1, lbl1), (oid2, lbl2)]):
            fig_g, ax_g = plt.subplots(figsize=(4.4, 4.7), dpi=130)
            im = stamps[oid]
            fin = im[np.isfinite(im)]
            med = float(np.median(fin))
            mad = max(1.4826 * float(np.median(np.abs(fin - med))), 1e-3)
            ax_g.imshow(im, origin="lower", cmap="gray_r", vmin=med - 2.5 * mad, vmax=med + 9.0 * mad, interpolation="nearest")
            x1, y1 = pos_px[oid1]
            x2, y2 = pos_px[oid2]
            ax_g.add_patch(plt.Circle((x1, y1), 5.0, fill=False, edgecolor="#2563eb", lw=1.5, ls="--"))
            ax_g.add_patch(plt.Circle((x2, y2), 5.0, fill=False, edgecolor="#e11d48", lw=1.5, ls="-"))
            ax_g.set_title(f"{trk} — {lbl}\nCFHT 3.6m (320s gri), Fixed Sky (14.4\" × 14.4\")", fontsize=9.0, fontweight="bold")
            ax_g.set_xticks([])
            ax_g.set_yticks([])
            plt.tight_layout()
            tmp_p = cdir / f"_blink_tmp_{idx_f}.png"
            fig_g.savefig(tmp_p, dpi=130)
            plt.close(fig_g)
            gif_frames.append(Image.open(tmp_p).convert("P", palette=Image.ADAPTIVE))
            tmp_p.unlink()
        gif_p = cdir / f"{trk}_night1_blink.gif"
        gif_frames[0].save(gif_p, save_all=True, append_images=gif_frames[1:], duration=650, loop=0)
        shutil.copy2(gif_p, ART_DIR / gif_p.name)
        print(f"Saved blink GIF -> {gif_p}", flush=True)

    plt.suptitle("Direct Intra-Night Motion Proof on Night 1 (2021-04-20, CFHT 3.6m MegaPrime) — Fixed-Sky Gaia-Registered Frames", fontsize=11.5, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_m = BASE_DIR / "fig_ddlc3_night1_motion.png"
    fig.savefig(out_m, dpi=165)
    plt.close(fig)
    shutil.copy2(out_m, ART_DIR / out_m.name)
    print(f"Saved Night-1 motion proof figure -> {out_m}", flush=True)

    # Also copy the two GOLD full-epoch diff grids into ART_DIR!
    for cname, fname in [
        ("CFHT_DDLC3_2021_SOUTH_C002", "LSDD002_GOLD_11exp_diff_grid.png"),
        ("CFHT_DDLC3_2021_SOUTH_C003", "LSDD003_GOLD_14exp_diff_grid.png"),
    ]:
        shutil.copy2(BASE_DIR / cname / fname, ART_DIR / fname)
        print(f"Copied {fname} -> {ART_DIR / fname}", flush=True)


def main():
    gaia_df = pd.read_parquet(DATA_DIR / "cfht_deep/gaia_CFHT_DDLC3_2021.parquet")
    f2 = fit_bound_and_grid(BASE_DIR / "CFHT_DDLC3_2021_SOUTH_C002/LSDD002_GOLD_summary.json", 39.6)
    f3 = fit_bound_and_grid(BASE_DIR / "CFHT_DDLC3_2021_SOUTH_C003/LSDD003_GOLD_summary.json", 36.4)
    make_six_panel_figure(f2, f3)
    make_night1_motion_and_gifs(gaia_df)


if __name__ == "__main__":
    main()
