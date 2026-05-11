"""Tests for sdg.config — env loading and path constants."""

from __future__ import annotations

from pathlib import Path


def test_project_root_points_to_repo() -> None:
    from sdg.config import PROJECT_ROOT

    assert PROJECT_ROOT.is_dir()
    assert (PROJECT_ROOT / "sdg").is_dir()
    assert (PROJECT_ROOT / "pyproject.toml").is_file()


def test_path_constants_are_paths() -> None:
    from sdg.config import DATA_DIR, LOG_DIR, PROMPTS_DIR

    for p in (DATA_DIR, LOG_DIR, PROMPTS_DIR):
        assert isinstance(p, Path)


def test_default_generation_settings() -> None:
    from sdg.config import (
        API_RETRY_ATTEMPTS,
        API_RETRY_BASE_DELAY,
        DEFAULT_ITEMS_PER_CATEGORY,
        DEFAULT_MODEL,
        REQUEST_DELAY,
    )

    assert DEFAULT_MODEL == "llama-3.3-70b-versatile"
    assert DEFAULT_ITEMS_PER_CATEGORY == 12
    assert REQUEST_DELAY > 0
    assert API_RETRY_ATTEMPTS >= 1
    assert API_RETRY_BASE_DELAY > 0
