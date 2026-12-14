"""Fail-closed archive HTTP/TAP/VizieR-CfA/Gaia-CDN utilities with certifi TLS."""

from __future__ import annotations

import io
import json
import os
import shutil
from pathlib import Path
from typing import Any

import certifi
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

VIZIER_CFA_ASU = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
GAIA_TAP_SYNC = "https://gea.esac.esa.int/tap-server/tap/sync"
NEA_TAP_SYNC = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
SIMBAD_TAP_SYNC = "https://simbad.cds.unistra.fr/simbad/sim-tap/sync"
SIMBAD_CFA_TAP = "https://simbad.harvard.edu/simbad/sim-tap/sync"
EXOFOP_TARGET = "https://exofop.ipac.caltech.edu/tess/target.php"
TESSCUT_SECTOR = "https://mast.stsci.edu/tesscut/api/v0.1/sector"
ZTF_LC_API = "https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves"
DSS_SEARCH = "https://archive.stsci.edu/cgi-bin/dss_search"
PS1_FILENAMES = "https://ps1images.stsci.edu/cgi-bin/ps1filenames.py"
PS1_FITSCUT = "https://ps1images.stsci.edu/cgi-bin/fitscut.cgi"


def make_session(retries: int = 3, backoff: float = 0.6) -> requests.Session:
    """Create a requests.Session pinned to certifi CA bundle with retries."""
    s = requests.Session()
    s.verify = certifi.where()
    s.headers.update({"User-Agent": "Mozilla/5.0 (AstronomyStudio/2.0; +https://github.com/lskarada/astronomy-discoveries)"})
    retry = Retry(
        total=retries,
        backoff_factor=backoff,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "POST", "HEAD"),
    )
    adapter = HTTPAdapter(max_retries=retry)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


def check_disk_cap(data_dir: Path, max_gb: float = 150.0) -> float:
    """Return current directory size in GB and raise RuntimeError if cap exceeded."""
    total_bytes = sum(p.stat().st_size for p in Path(data_dir).rglob("*") if p.is_file()) if Path(data_dir).exists() else 0
    gb = total_bytes / (1024.0**3)
    if gb > max_gb:
        raise RuntimeError(f"Disk cap exceeded in {data_dir}: {gb:.2f} GB > {max_gb:.1f} GB")
    return gb


def http_get_strict(
    session: requests.Session,
    url: str,
    params: dict[str, Any] | None = None,
    timeout: float = 35.0,
) -> requests.Response:
    """Fail-closed HTTP GET: raises RuntimeError on any non-200 status."""
    r = session.get(url, params=params, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code} from {url}: {r.text[:200]}")
    return r


def vizier_cfa(
    session: requests.Session,
    catalog: str,
    ra_deg: float,
    dec_deg: float,
    radius_arcsec: float = 60.0,
    all_cols: bool = True,
    max_rows: int = 50,
    timeout: float = 25.0,
) -> list[dict[str, str]]:
    """Query Harvard CfA VizieR mirror fail-closed; returns parsed list of row dicts."""
    params = {
        "-source": catalog,
        "-c": f"{ra_deg:.7f} {dec_deg:+.7f}",
        "-c.rs": str(radius_arcsec),
        "-out.max": str(max_rows),
    }
    if all_cols:
        params["-out.all"] = "1"
    r = http_get_strict(session, VIZIER_CFA_ASU, params=params, timeout=timeout)
    lines = [ln for ln in r.text.splitlines() if ln.strip() and not ln.startswith("#") and not ln.startswith("-")]
    if len(lines) < 3:
        return []
    cols = [c.strip() for c in lines[0].split("\t")]
    rows = []
    for ln in lines[2:]:
        vals = [v.strip() for v in ln.split("\t")]
        rows.append(dict(zip(cols, vals)))
    return rows


def tap_query_csv(
    session: requests.Session,
    tap_url: str,
    adql: str,
    timeout: float = 45.0,
) -> list[dict[str, str]]:
    """Execute a synchronous TAP ADQL query returning CSV rows fail-closed."""
    import csv

    r = http_get_strict(
        session,
        tap_url,
        params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
        timeout=timeout,
    )
    text = r.text.strip()
    if text.startswith("<?xml") and "ERROR" in text:
        raise RuntimeError(f"TAP query returned VOTABLE error from {tap_url}: {text[:300]}")
    reader = csv.DictReader(io.StringIO(text))
    return list(reader)


def fetch_exofop_json(session: requests.Session, tic_id: int, timeout: float = 25.0) -> dict[str, Any]:
    r = http_get_strict(session, EXOFOP_TARGET, params={"id": str(tic_id), "json": ""}, timeout=timeout)
    return r.json()


def fetch_mast_tess_sectors(session: requests.Session, ra_deg: float, dec_deg: float, timeout: float = 25.0) -> list[int]:
    r = http_get_strict(session, TESSCUT_SECTOR, params={"ra": ra_deg, "dec": dec_deg}, timeout=timeout)
    return [int(x["sector"]) for x in r.json().get("results", [])]


def fetch_ztf_band_csv(
    session: requests.Session,
    ra_deg: float,
    dec_deg: float,
    band: str,
    radius_deg: float = 0.00083,
    out_path: Path | None = None,
    timeout: float = 120.0,
) -> bytes:
    url = f"{ZTF_LC_API}?POS=CIRCLE+{ra_deg}+{dec_deg}+{radius_deg}&BANDNAME={band}&FORMAT=CSV"
    r = http_get_strict(session, url, timeout=timeout)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(r.content)
    return r.content


class HTTPRangeFile(io.RawIOBase):
    """Minimal HTTP byte-range seekable file for PyArrow remote Parquet pruning (Gaia DR4 CDN)."""

    def __init__(self, session: requests.Session, url: str, timeout: float = 45.0):
        self.session = session
        self.url = url
        self.timeout = timeout
        head = session.head(url, timeout=timeout, allow_redirects=True)
        if head.status_code != 200 or "Content-Length" not in head.headers:
            raise RuntimeError(f"HTTPRangeFile HEAD failed ({head.status_code}) for {url}")
        self._size = int(head.headers["Content-Length"])
        self._pos = 0
        self.bytes_fetched = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = self._size + offset
        self._pos = max(0, min(self._pos, self._size))
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self._size:
            return b""
        end = self._size - 1 if size < 0 else min(self._pos + size - 1, self._size - 1)
        r = self.session.get(self.url, headers={"Range": f"bytes={self._pos}-{end}"}, timeout=self.timeout)
        if r.status_code not in (200, 206):
            raise RuntimeError(f"Range GET failed ({r.status_code}) on {self.url}")
        data = r.content
        self._pos += len(data)
        self.bytes_fetched += len(data)
        return data

    def readinto(self, b: bytearray) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n
