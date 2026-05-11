"""Content model for DIY repair Q&A items."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Category = Literal[
    "appliance_repair",
    "electrical_repair",
    "general_home_repair",
    "hvac_maintenance",
    "plumbing_repair",
]

CATEGORIES: list[str] = list(Category.__args__)  # type: ignore[attr-defined]


class QAItem(BaseModel):
    """7-field DIY repair Q&A item. Content only — no metadata.

    Structural constraints only (steps >= 3, tools >= 1, tips >= 1,
    all strings non-empty). Quality-level checks (min char lengths,
    blocklists) live in the Step 2 gate — see Decision 5 in
    .claude/decisions.md.
    """

    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    equipment_problem: str = Field(min_length=1)
    tools_required: list[str] = Field(min_length=1)
    steps: list[str] = Field(min_length=3)
    safety_info: str = Field(min_length=1)
    tips: list[str] = Field(min_length=1)
