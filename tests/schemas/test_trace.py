"""Tests for sdg.schemas.trace — GateResult and Trace."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from sdg.schemas.labels import HumanLabel, JudgeLabel
from sdg.schemas.qa import QAItem
from sdg.schemas.trace import GateReport, GateResult, Trace

# ── Helpers ───────────────────────────────────────────────────────────────────


def _ts() -> datetime:
    return datetime(2026, 5, 11, 12, 0, 0, tzinfo=UTC)


def _make_qa_item() -> QAItem:
    return QAItem(
        question="How do I fix a leaky faucet?",
        answer="Turn off the water supply, replace the washer, reassemble.",
        equipment_problem="Leaky kitchen faucet",
        tools_required=["adjustable wrench"],
        steps=[
            "Turn off water supply",
            "Remove faucet handle",
            "Replace the worn washer",
        ],
        safety_info="Turn off the water supply before disassembly.",
        tips=["Photo the assembly before taking it apart."],
    )


def _make_trace_kwargs() -> dict[str, Any]:
    return {
        "trace_id": "qa_abc123",
        "run_id": "run_20260511_120000",
        "category": "plumbing_repair",
        "prompt_variant": "baseline_v1",
        "model": "llama-3.3-70b-versatile",
        "timestamp": _ts(),
        "item": _make_qa_item(),
    }


# ── GateResult ────────────────────────────────────────────────────────────────


def test_gate_result_passed() -> None:
    gate = GateResult(passed=True, schema_valid=True)
    assert gate.passed is True
    assert gate.checks_failed == []
    assert gate.dropped_reason is None


def test_gate_result_failed_with_checks() -> None:
    gate = GateResult(
        passed=False,
        schema_valid=True,
        checks_failed=["D2:safety_info_too_short", "D6:tips_generic_phrase"],
        dropped_reason="Failed 2 quality pre-checks",
    )
    assert gate.passed is False
    assert len(gate.checks_failed) == 2
    assert gate.checks_failed[0].startswith("D2:")


# ── Trace — construction ─────────────────────────────────────────────────────


def test_trace_step1_only() -> None:
    trace = Trace(**_make_trace_kwargs())
    assert trace.trace_id == "qa_abc123"
    assert trace.run_id == "run_20260511_120000"
    assert trace.category == "plumbing_repair"
    assert trace.gate_result is None
    assert trace.human_label is None
    assert trace.judge_label is None


def test_trace_rejects_invalid_category() -> None:
    kwargs = _make_trace_kwargs()
    kwargs["category"] = "woodworking"
    with pytest.raises(ValidationError, match="category"):
        Trace(**kwargs)


# ── Trace — progressive assembly ──────────────────────────────────────────────


def test_trace_with_gate_result() -> None:
    trace = Trace(**_make_trace_kwargs())
    trace.gate_result = GateResult(passed=True, schema_valid=True)
    assert trace.gate_result is not None
    assert trace.gate_result.passed is True


def test_trace_with_human_label() -> None:
    trace = Trace(**_make_trace_kwargs())
    trace.human_label = HumanLabel(
        trace_id="qa_abc123",
        timestamp=_ts(),
        answer_completeness=True,
        safety_specificity=True,
        tool_realism=True,
        scope_appropriateness=True,
        context_clarity=True,
        tip_usefulness=True,
    )
    assert trace.human_label is not None
    assert trace.human_label.labeler == "human"
    assert trace.human_label.overall_pass is True


def test_trace_with_judge_label() -> None:
    trace = Trace(**_make_trace_kwargs())
    trace.judge_label = JudgeLabel(
        trace_id="qa_abc123",
        timestamp=_ts(),
        answer_completeness=True,
        safety_specificity=False,
        tool_realism=True,
        scope_appropriateness=True,
        context_clarity=True,
        tip_usefulness=True,
        judge_prompt_version="v1",
        judge_model="openai/gpt-4o",
    )
    assert trace.judge_label is not None
    assert trace.judge_label.labeler == "llm_judge"
    assert trace.judge_label.overall_pass is False


# ── Trace — serialization ────────────────────────────────────────────────────


def test_trace_json_roundtrip() -> None:
    trace = Trace(**_make_trace_kwargs())
    trace.gate_result = GateResult(passed=True, schema_valid=True)
    trace.human_label = HumanLabel(
        trace_id="qa_abc123",
        timestamp=_ts(),
        answer_completeness=True,
        safety_specificity=True,
        tool_realism=True,
        scope_appropriateness=True,
        context_clarity=True,
        tip_usefulness=True,
    )
    json_str = trace.model_dump_json()
    rebuilt = Trace.model_validate_json(json_str)
    assert rebuilt.trace_id == trace.trace_id
    assert rebuilt.gate_result is not None
    assert rebuilt.gate_result.passed is True
    assert rebuilt.human_label is not None
    assert rebuilt.human_label.overall_pass is True
    assert rebuilt.judge_label is None


def test_trace_model_dump_json_mode() -> None:
    """Verify datetime serializes to string with mode='json'."""
    trace = Trace(**_make_trace_kwargs())
    data = trace.model_dump(mode="json")
    assert isinstance(data["timestamp"], str)
    assert "2026-05-11" in data["timestamp"]


# ── GateReport ──────────────────────────────────────────────────────────────


def test_gate_report_construction() -> None:
    report = GateReport(
        run_id="run_20260511_120000_a3f1",
        prompt_variant="baseline_v1",
        model="llama-3.3-70b-versatile",
        input_file="baseline_v1_run_20260511_120000_a3f1.jsonl",
        timestamp=_ts(),
        total_items=60,
        passed_items=52,
        failed_items=6,
        duplicates_removed=2,
        skipped_already_gated=0,
        per_check_drop_counts={"D2:safety_info_too_short": 3, "D6:generic_tip_phrase": 3},
        per_category_counts={"appliance_repair": 11, "plumbing_repair": 10},
        distribution_pass=True,
        gate_pass=True,
    )
    assert report.passed_items == 52
    assert report.distribution_pass is True


def test_gate_report_pass_rate() -> None:
    report = GateReport(
        run_id="run_1",
        prompt_variant="baseline_v1",
        model="llama-3.3-70b-versatile",
        input_file="test.jsonl",
        timestamp=_ts(),
        total_items=100,
        passed_items=85,
        failed_items=10,
        duplicates_removed=5,
        skipped_already_gated=0,
        per_check_drop_counts={},
        per_category_counts={},
        distribution_pass=True,
        gate_pass=True,
    )
    assert report.pass_rate == 0.85


def test_gate_report_pass_rate_zero_items() -> None:
    report = GateReport(
        run_id="run_1",
        prompt_variant="baseline_v1",
        model="llama-3.3-70b-versatile",
        input_file="test.jsonl",
        timestamp=_ts(),
        total_items=0,
        passed_items=0,
        failed_items=0,
        duplicates_removed=0,
        skipped_already_gated=0,
        per_check_drop_counts={},
        per_category_counts={},
        distribution_pass=False,
        gate_pass=False,
    )
    assert report.pass_rate == 0.0


def test_gate_report_exit_code() -> None:
    passing = GateReport(
        run_id="run_1",
        prompt_variant="baseline_v1",
        model="llama-3.3-70b-versatile",
        input_file="test.jsonl",
        timestamp=_ts(),
        total_items=60,
        passed_items=55,
        failed_items=5,
        duplicates_removed=0,
        skipped_already_gated=0,
        per_check_drop_counts={},
        per_category_counts={},
        distribution_pass=True,
        gate_pass=True,
    )
    assert passing.exit_code == 0

    failing = passing.model_copy(update={"gate_pass": False})
    assert failing.exit_code == 1


def test_gate_report_json_roundtrip() -> None:
    report = GateReport(
        run_id="run_1",
        prompt_variant="baseline_v1",
        model="llama-3.3-70b-versatile",
        input_file="test.jsonl",
        timestamp=_ts(),
        total_items=60,
        passed_items=52,
        failed_items=6,
        duplicates_removed=2,
        skipped_already_gated=0,
        per_check_drop_counts={"D2:safety_info_too_short": 3},
        per_category_counts={"appliance_repair": 11},
        distribution_pass=True,
        gate_pass=True,
    )
    json_str = report.model_dump_json()
    rebuilt = GateReport.model_validate_json(json_str)
    assert rebuilt.pass_rate == report.pass_rate
    assert rebuilt.exit_code == 0
