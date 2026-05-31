"""Tests for src.paths helpers."""
from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.paths import load_env_file


def test_load_env_file_sets_missing_vars(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\nCENSUS_API_KEY=test-key-from-file\nUNSET_VAR=1\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("CENSUS_API_KEY", raising=False)
    assert load_env_file(env_file) is True
    assert os.environ["CENSUS_API_KEY"] == "test-key-from-file"


def test_load_env_file_does_not_override_existing(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("CENSUS_API_KEY=from-file\n", encoding="utf-8")
    monkeypatch.setenv("CENSUS_API_KEY", "from-shell")
    load_env_file(env_file)
    assert os.environ["CENSUS_API_KEY"] == "from-shell"


def test_load_env_file_missing_returns_false(tmp_path):
    assert load_env_file(tmp_path / "missing.env") is False
