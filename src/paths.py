"""
Project path helpers.

Resolves the standard `data/` and `outputs/` locations relative to the
repository root (derived from this file's location), so scripts work no
matter which directory they are launched from — replacing the previous
"must be run from the repo root" requirement for relative paths.
"""
from pathlib import Path

# src/paths.py -> parents[1] is the repository root
REPO_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"            # cached raw downloads from the DC API
INTERIM_DIR = DATA_DIR / "interim"   # intermediate per-stage outputs
PROCESSED_DIR = DATA_DIR / "processed"  # final model-ready tables
OUTPUTS_DIR = REPO_ROOT / "outputs"  # plots, summaries, model traces


def ensure_dirs() -> None:
    """Create the standard data/output directories if they do not exist."""
    for d in (RAW_DIR, INTERIM_DIR, PROCESSED_DIR, OUTPUTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


# Create on import so callers can write immediately.
ensure_dirs()
