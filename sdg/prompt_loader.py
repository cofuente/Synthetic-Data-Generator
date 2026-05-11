"""Load prompt templates with YAML frontmatter and category context files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from sdg.schemas.qa import CATEGORIES


def load_prompt(path: Path) -> tuple[dict[str, Any], str]:
    """Parse a markdown file with optional YAML frontmatter.

    Returns (frontmatter_dict, body_text). If no frontmatter is present,
    returns ({}, full_text).
    """
    if not path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {path}")

    content = path.read_text(encoding="utf-8").strip()

    if not content.startswith("---"):
        return {}, content

    parts = content.split("---", maxsplit=2)
    if len(parts) < 3:
        return {}, content

    frontmatter: dict[str, Any] = yaml.safe_load(parts[1]) or {}
    body = parts[2].strip()
    return frontmatter, body


def load_category_contexts(context_dir: Path) -> dict[str, str]:
    """Load all 5 category context files. Fail fast if any are missing."""
    contexts: dict[str, str] = {}
    for category in CATEGORIES:
        path = context_dir / f"{category}.md"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing category context file: {path}\n"
                f"Expected one .md file per category in {context_dir}/"
            )
        contexts[category] = path.read_text(encoding="utf-8").strip()
    return contexts
