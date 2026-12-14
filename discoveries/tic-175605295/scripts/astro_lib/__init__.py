"""Reusable zero-trust archival astronomy library (Astronomy Studio v2)."""

from pathlib import Path

ASTRONOMY_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ASTRONOMY_ROOT / "data"
CANDIDATES_DIR = ASTRONOMY_ROOT / "candidates"
PUBLIC_REPO_DIR = ASTRONOMY_ROOT / "public_repo"
