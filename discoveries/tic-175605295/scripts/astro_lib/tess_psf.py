"""TESS FFI step-jump detection, clean corner-sky selection, and c0=0 Moffat PSF checks."""

from __future__ import annotations

import numpy as np


def detect_step_jumps(
    t: np.ndarray,
    y: np.ndarray,
    t_center: float,
    half_transit_d: float = 0.25,
    min_side: int = 6,
    sigma_thresh: float = 4.0,
) -> list[dict[str, float]]:
    """Detect abrupt OOT step discontinuities (e.g. TESS spacecraft focus/pointing jumps).

    Scans out-of-transit cadences (`|t - t_center| > half_transit_d`) for split points where
    the left/right median flux shift exceeds `sigma_thresh` relative to robust OOT MAD scatter.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    oot = np.abs(t - t_center) > half_transit_d
    to, yo = t[oot], y[oot]
    order = np.argsort(to)
    to, yo = to[order], yo[order]
    n = len(to)
    if n < 2 * min_side:
        return []
    mad = 1.4826 * float(np.median(np.abs(yo - np.median(yo))))
    if mad <= 0:
        return []
    best = None
    best_l1 = float(np.sum(np.abs(yo - np.median(yo))))
    for i in range(min_side, n - min_side + 1):
        # Skip splitting across the transit gap itself
        if to[i] - to[i - 1] > 1.5 * half_transit_d:
            continue
        left, right = yo[:i], yo[i:]
        med_l = float(np.median(left))
        med_r = float(np.median(right))
        diff = med_r - med_l
        # Estimate robust scatter from residuals AFTER removing the candidate step
        resid = np.concatenate([left - med_l, right - med_r])
        mad_r = 1.4826 * float(np.median(np.abs(resid)))
        se = max(mad_r, 1e-6) * np.sqrt(1.0 / len(left) + 1.0 / len(right))
        z = abs(diff) / se
        l1_split = float(np.sum(np.abs(resid)))
        if z >= sigma_thresh and abs(diff) >= 0.004 and l1_split < best_l1:
            best_l1 = l1_split
            best = {
                "t_jump": float(0.5 * (to[i - 1] + to[i])),
                "delta_flux": diff,
                "z_score": float(z),
                "n_right": int(len(right)),
            }
    return [best] if best is not None else []


def select_clean_corner_sky(ny: int, nx: int, star_xys: list[tuple[float, float]], corner_size: int = 2) -> np.ndarray:
    """Return boolean mask for the cleanest `corner_size x corner_size` corner farthest from all bright stars."""
    corners = [
        (0, corner_size, 0, corner_size),
        (0, corner_size, nx - corner_size, nx),
        (ny - corner_size, ny, 0, corner_size),
        (ny - corner_size, ny, nx - corner_size, nx),
    ]
    best_mask = None
    best_min_dist = -1.0
    for y0, y1, x0, x1 in corners:
        cy, cx = 0.5 * (y0 + y1 - 1), 0.5 * (x0 + x1 - 1)
        min_d = min(np.hypot(cx - sx, cy - sy) for sx, sy in star_xys) if star_xys else 999.0
        if min_d > best_min_dist:
            best_min_dist = min_d
            m = np.zeros((ny, nx), dtype=bool)
            m[y0:y1, x0:x1] = True
            best_mask = m
    assert best_mask is not None
    return best_mask
