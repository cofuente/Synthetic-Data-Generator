"""Tests for sdg.schemas.qa — Category type alias and QAItem model."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from sdg.schemas.qa import Category, QAItem

# ── Category ──────────────────────────────────────────────────────────────────


VALID_CATEGORIES: list[str] = [
    "appliance_repair",
    "electrical_repair",
    "general_home_repair",
    "hvac_maintenance",
    "plumbing_repair",
]


def test_category_accepts_all_five_values() -> None:
    """Every valid category string is accepted when used as a Pydantic field."""
    from pydantic import BaseModel

    class _Holder(BaseModel):
        cat: Category

    for cat in VALID_CATEGORIES:
        holder = _Holder(cat=cat)  # type: ignore[arg-type]
        assert holder.cat == cat


def test_category_rejects_invalid_value() -> None:
    from pydantic import BaseModel

    class _Holder(BaseModel):
        cat: Category

    with pytest.raises(ValidationError):
        _Holder(cat="woodworking")  # type: ignore[arg-type]


# ── QAItem — valid construction ───────────────────────────────────────────────


def _make_valid_kwargs() -> dict[str, Any]:
    """Minimal valid QAItem fields — reused across tests."""
    return {
        "question": "How do I fix a leaky faucet?",
        "answer": "Turn off the water supply, replace the washer, reassemble.",
        "equipment_problem": "Leaky kitchen faucet",
        "tools_required": ["adjustable wrench", "replacement washer"],
        "steps": [
            "Turn off water supply under the sink",
            "Remove the faucet handle with a screwdriver",
            "Replace the worn washer with a new one",
        ],
        "safety_info": "Turn off the water supply before disassembling the faucet.",
        "tips": ["Take a photo of the assembly before disassembly for reference."],
    }


def test_qa_item_valid_construction() -> None:
    item = QAItem(**_make_valid_kwargs())
    assert item.question == "How do I fix a leaky faucet?"
    assert len(item.steps) == 3
    assert len(item.tools_required) == 2
    assert len(item.tips) == 1


def test_qa_item_serialization_roundtrip() -> None:
    item = QAItem(**_make_valid_kwargs())
    data = item.model_dump()
    rebuilt = QAItem(**data)
    assert rebuilt == item


# ── QAItem — constraint violations ───────────────────────────────────────────


def test_qa_item_rejects_empty_question() -> None:
    kwargs = _make_valid_kwargs()
    kwargs["question"] = ""
    with pytest.raises(ValidationError, match="question"):
        QAItem(**kwargs)


def test_qa_item_rejects_empty_safety_info() -> None:
    kwargs = _make_valid_kwargs()
    kwargs["safety_info"] = ""
    with pytest.raises(ValidationError, match="safety_info"):
        QAItem(**kwargs)


def test_qa_item_rejects_fewer_than_3_steps() -> None:
    kwargs = _make_valid_kwargs()
    kwargs["steps"] = ["Step one", "Step two"]
    with pytest.raises(ValidationError, match="steps"):
        QAItem(**kwargs)


def test_qa_item_rejects_empty_tools_required() -> None:
    kwargs = _make_valid_kwargs()
    kwargs["tools_required"] = []
    with pytest.raises(ValidationError, match="tools_required"):
        QAItem(**kwargs)


def test_qa_item_rejects_empty_tips() -> None:
    kwargs = _make_valid_kwargs()
    kwargs["tips"] = []
    with pytest.raises(ValidationError, match="tips"):
        QAItem(**kwargs)
