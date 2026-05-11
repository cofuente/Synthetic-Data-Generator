"""Tests for sdg.prompt_loader — YAML frontmatter parsing and prompt loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from sdg.prompt_loader import load_category_contexts, load_prompt

# ── Frontmatter parsing ──────────────────────────────────────────────────────


def test_load_prompt_parses_frontmatter(tmp_path: Path) -> None:
    md = tmp_path / "test.md"
    md.write_text(
        "---\nvariant: test_v1\ntemperature: 0.7\nschema_retries: 2\n---\nYou are a helper."
    )
    meta, body = load_prompt(md)
    assert meta["variant"] == "test_v1"
    assert meta["temperature"] == 0.7
    assert meta["schema_retries"] == 2
    assert body == "You are a helper."


def test_load_prompt_no_frontmatter(tmp_path: Path) -> None:
    md = tmp_path / "test.md"
    md.write_text("Just a plain prompt with no frontmatter.")
    meta, body = load_prompt(md)
    assert meta == {}
    assert body == "Just a plain prompt with no frontmatter."


def test_load_prompt_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_prompt(tmp_path / "nonexistent.md")


def test_load_prompt_empty_frontmatter(tmp_path: Path) -> None:
    md = tmp_path / "test.md"
    md.write_text("---\n---\nBody text here.")
    meta, body = load_prompt(md)
    assert meta == {}
    assert body == "Body text here."


# ── Category context loading ─────────────────────────────────────────────────


def test_load_category_contexts(tmp_path: Path) -> None:
    ctx_dir = tmp_path / "category_context"
    ctx_dir.mkdir()
    for cat in [
        "appliance_repair",
        "electrical_repair",
        "general_home_repair",
        "hvac_maintenance",
        "plumbing_repair",
    ]:
        (ctx_dir / f"{cat}.md").write_text(f"Context for {cat}.")
    contexts = load_category_contexts(ctx_dir)
    assert len(contexts) == 5
    assert contexts["appliance_repair"] == "Context for appliance_repair."


def test_load_category_contexts_missing_file(tmp_path: Path) -> None:
    ctx_dir = tmp_path / "category_context"
    ctx_dir.mkdir()
    # Only create 4 of 5
    for cat in [
        "appliance_repair",
        "electrical_repair",
        "general_home_repair",
        "hvac_maintenance",
    ]:
        (ctx_dir / f"{cat}.md").write_text(f"Context for {cat}.")
    with pytest.raises(FileNotFoundError, match="plumbing_repair"):
        load_category_contexts(ctx_dir)
