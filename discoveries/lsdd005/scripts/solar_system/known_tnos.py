"""Fast local known-TNO catalog matcher powered by MPC_Distant.txt (9,558 known TNOs & Centaurs).

Used for:
  1. Instant 0.05-s pre-screening of blind linker hits before calling live MPC MPChecker.
  2. Live recall validation on every searched sky tile (verifying our pipeline recovers known TNOs in-field).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from astropy.time import Time

from . import DATA_DIR
from .orbit_math import GM_SUN, observer_barycentric_au, unit_to_radec

MPC_DISTANT_LOCAL = DATA_DIR / "MPC_Distant.txt"

_PACKED_CHAR = {str(i): i for i in range(10)}
for _i, _c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ", start=10):
    _PACKED_CHAR[_c] = _i


def _unpack_mpc_epoch_mjd(packed: str) -> float:
    """Decode 5-char MPC packed epoch (e.g. 'K2669' -> 2026-06-09) to MJD."""
    century = {"I": 1800, "J": 1900, "K": 2000, "L": 2100}[packed[0]]
    yr = century + int(packed[1:3])
    mo = _PACKED_CHAR[packed[3]]
    dy = _PACKED_CHAR[packed[4]]
    return float(Time(f"{yr:04d}-{mo:02d}-{dy:02d}T00:00:00", format="isot", scale="tt").mjd)


class KnownTNOCatalog:
    def __init__(self, path: Path = MPC_DISTANT_LOCAL):
        lines = path.read_text().splitlines()
        desigs, readable_desigs, H, ep_mjd, M0, w, Om, inc, ecc, a_au, n_rad_d = [], [], [], [], [], [], [], [], [], [], []
        for ln in lines:
            if len(ln) < 103:
                continue
            try:
                des = ln[:7].strip()
                rdes = ln[166:194].strip() if len(ln) >= 175 else des
                if not rdes:
                    rdes = des
                h_val = float(ln[8:13]) if ln[8:13].strip() else 99.0
                ep = _unpack_mpc_epoch_mjd(ln[20:25].strip())
                m_rad = math.radians(float(ln[26:35]))
                w_rad = math.radians(float(ln[37:46]))
                om_rad = math.radians(float(ln[48:57]))
                inc_rad = math.radians(float(ln[59:68]))
                e_val = float(ln[70:79])
                a_val = float(ln[92:103])
            except Exception:
                continue
            if a_val <= 1.0 or e_val >= 0.9995:
                continue
            desigs.append(des)
            readable_desigs.append(rdes)
            H.append(h_val)
            ep_mjd.append(ep)
            M0.append(m_rad)
            w.append(w_rad)
            Om.append(om_rad)
            inc.append(inc_rad)
            ecc.append(e_val)
            a_au.append(a_val)
            n_rad_d.append(math.sqrt(GM_SUN / (a_val**3)))

        self.desigs = np.array(desigs)
        self.readable_desigs = np.array(readable_desigs)
        self.H = np.array(H, dtype=float)
        self.ep_mjd = np.array(ep_mjd, dtype=float)
        self.M0 = np.array(M0, dtype=float)
        self.w = np.array(w, dtype=float)
        self.Om = np.array(Om, dtype=float)
        self.inc = np.array(inc, dtype=float)
        self.ecc = np.array(ecc, dtype=float)
        self.a = np.array(a_au, dtype=float)
        self.n = np.array(n_rad_d, dtype=float)

        # Precompute P and Q equatorial unit vectors (IAU 2006 obliquity)
        eps = math.radians(84381.406 / 3600.0)
        ce, se = math.cos(eps), math.sin(eps)
        cw, sw = np.cos(self.w), np.sin(self.w)
        cO, sO = np.cos(self.Om), np.sin(self.Om)
        ci, si = np.cos(self.inc), np.sin(self.inc)

        px_e = cO * cw - sO * sw * ci
        py_e = sO * cw + cO * sw * ci
        pz_e = sw * si
        qx_e = -cO * sw - sO * cw * ci
        qy_e = -sO * sw + cO * cw * ci
        qz_e = cw * si

        self.P = np.column_stack([px_e, ce * py_e - se * pz_e, se * py_e + ce * pz_e])
        self.Q = np.column_stack([qx_e, ce * qy_e - se * qz_e, se * qy_e + ce * qz_e])

    def predict_all_at_mjd(self, mjd_utc: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized 2-body topocentric/geocentric prediction for all 9,558 known TNOs at mjd_utc (~0.005 s)."""
        M = (self.M0 + self.n * (mjd_utc - self.ep_mjd)) % (2.0 * np.pi)
        E = M.copy()
        for _ in range(7):
            E -= (E - self.ecc * np.sin(E) - M) / (1.0 - self.ecc * np.cos(E))
        cE = np.cos(E)
        sE = np.sin(E)
        r_helio = self.a * (1.0 - self.ecc * cE)
        x_orb = self.a * (cE - self.ecc)
        y_orb = self.a * np.sqrt(1.0 - self.ecc**2) * sE
        X_h = x_orb[:, None] * self.P + y_orb[:, None] * self.Q

        obs_bary, sun_bary = observer_barycentric_au(mjd_utc, "500")
        obs_helio = obs_bary - sun_bary
        rho = X_h - obs_helio[None, :]
        delta = np.linalg.norm(rho, axis=-1)
        ra, dec = unit_to_radec(rho)
        vmag = self.H + 5.0 * np.log10(np.maximum(r_helio * delta, 1.0))
        return ra, dec, vmag, r_helio

    def match_position(self, ra_deg: float, dec_deg: float, mjd_utc: float, tol_arcmin: float = 3.0) -> list[dict[str, Any]]:
        """Return known TNOs within tol_arcmin of (ra_deg, dec_deg) at mjd_utc (2-body approx ~0.5' accuracy)."""
        ra, dec, vmag, r_h = self.predict_all_at_mjd(mjd_utc)
        dra = (((ra - ra_deg + 180.0) % 360.0) - 180.0) * math.cos(math.radians(dec_deg))
        ddec = dec - dec_deg
        sep_am = np.hypot(dra, ddec) * 60.0
        idx = np.where(sep_am <= tol_arcmin)[0]
        hits = []
        for i in idx:
            hits.append(
                {
                    "desig": str(self.desigs[i]),
                    "readable_desig": str(self.readable_desigs[i]),
                    "sep_arcmin": float(sep_am[i]),
                    "vmag_approx": float(vmag[i]),
                    "r_au": float(r_h[i]),
                    "H": float(self.H[i]),
                }
            )
        hits.sort(key=lambda x: x["sep_arcmin"])
        return hits
