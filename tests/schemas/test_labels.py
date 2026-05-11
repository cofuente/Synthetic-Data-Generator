"""Tests for sdg.schemas.labels — LabelBase, HumanLabel, JudgeLabel."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from sdg.schemas.labels import HumanLabel, JudgeLabel, LabelBase

# ── Fixtures ──────────────────────────────────────────────────────────────────


def _ts() -> datetime:
    return datetime(2026, 5, 11, 12, 0, 0, tzinfo=UTC)


def _all_pass_kwargs() -> dict[str, Any]:
    return {
        "trace_id": "qa_abc123",
        "timestamp": _ts(),
        "answer_completeness": True,
        "safety_specificity": True,
        "tool_realism": True,
        "scope_appropriateness": True,
        "context_clarity": True,
        "tip_usefulness": True,
    }


def _one_fail_kwargs() -> dict[str, Any]:
    kwargs = _all_pass_kwargs()
    kwargs["safety_specificity"] = False
    return kwargs


# ── LabelBase ─────────────────────────────────────────────────────────────────


def test_label_base_overall_pass_all_true() -> None:
    label = LabelBase(**_all_pass_kwargs())
    assert label.overall_pass is True


def test_label_base_overall_pass_one_false() -> None:
    label = LabelBase(**_one_fail_kwargs())
    assert label.overall_pass is False


def test_label_base_computed_field_in_serialization() -> None:
    label = LabelBase(**_all_pass_kwargs())
    data = label.model_dump()
    assert "overall_pass" in data
    assert data["overall_pass"] is True


def test_label_base_json_mode_serializes_datetime() -> None:
    label = LabelBase(**_all_pass_kwargs())
    data = label.model_dump(mode="json")
    assert isinstance(data["timestamp"], str)
    assert "2026-05-11" in data["timestamp"]


# ── HumanLabel ────────────────────────────────────────────────────────────────


def test_human_label_default_labeler() -> None:
    label = HumanLabel(**_all_pass_kwargs())
    assert label.labeler == "human"


def test_human_label_rejects_wrong_labeler() -> None:
    kwargs = _all_pass_kwargs()
    kwargs["labeler"] = "oops"
    with pytest.raises(ValidationError, match="labeler"):
        HumanLabel(**kwargs)


def test_human_label_serialization_roundtrip() -> None:
    label = HumanLabel(**_all_pass_kwargs())
    data = label.model_dump()
    rebuilt = HumanLabel(**data)
    assert rebuilt.trace_id == label.trace_id
    assert rebuilt.labeler == "human"
    assert rebuilt.overall_pass is True


# ── JudgeLabel ────────────────────────────────────────────────────────────────


def test_judge_label_requires_prompt_version_and_model() -> None:
    kwargs = _all_pass_kwargs()
    kwargs["judge_prompt_version"] = "v1"
    kwargs["judge_model"] = "openai/gpt-4o"
    label = JudgeLabel(**kwargs)
    assert label.labeler == "llm_judge"
    assert label.judge_prompt_version == "v1"
    assert label.judge_model == "openai/gpt-4o"


def test_judge_label_missing_prompt_version_fails() -> None:
    kwargs = _all_pass_kwargs()
    kwargs["judge_model"] = "openai/gpt-4o"
    with pytest.raises(ValidationError, match="judge_prompt_version"):
        JudgeLabel(**kwargs)


def test_judge_label_rejects_wrong_labeler() -> None:
    kwargs = _all_pass_kwargs()
    kwargs["labeler"] = "human"
    kwargs["judge_prompt_version"] = "v1"
    kwargs["judge_model"] = "openai/gpt-4o"
    with pytest.raises(ValidationError, match="labeler"):
        JudgeLabel(**kwargs)
