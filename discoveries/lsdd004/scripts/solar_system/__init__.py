"""Path A Outer Solar System (TNO / Dwarf Planet / Centaur) archival discovery engine."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "solar_system"
RESULTS_DIR = BASE_DIR / "results" / "solar_system"
CANDIDATES_DIR = BASE_DIR / "candidates"
