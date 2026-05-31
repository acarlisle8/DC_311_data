"""
Project path helpers.

Resolves the standard `data/` and `outputs/` locations relative to the
repository root (derived from this file's location), so scripts work no
matter which directory they are launched from — replacing the previous
"must be run from the repo root" requirement for relative paths.
"""
import os
from pathlib import Path

# src/paths.py -> parents[1] is the repository root
REPO_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"            # cached raw downloads from the DC API
INTERIM_DIR = DATA_DIR / "interim"   # intermediate per-stage outputs
PROCESSED_DIR = DATA_DIR / "processed"  # final model-ready tables
OUTPUTS_DIR = REPO_ROOT / "outputs"  # plots, summaries, model traces


def load_env_file(path: Path | None = None, *, override: bool = False) -> bool:
    """Load ``KEY=VALUE`` pairs from the repo-root ``.env`` into ``os.environ``.

    Blank lines and ``#`` comments are skipped. Variables already set in the
    environment are preserved unless ``override=True``. Never logs values.
    Returns True if the file existed and was read.
    """
    env_path = path or (REPO_ROOT / ".env")
    if not env_path.is_file():
        return False
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'\"")
        if not key:
            continue
        if not override and key in os.environ:
            continue
        os.environ[key] = value
    return True


def ensure_dirs() -> None:
    """Create the standard data/output directories if they do not exist."""
    for d in (RAW_DIR, INTERIM_DIR, PROCESSED_DIR, OUTPUTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


# Create on import so callers can write immediately.
ensure_dirs()
