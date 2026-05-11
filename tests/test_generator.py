"""Tests for sdg.generator — GenerationFailure model, retry logic, JSONL output."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from sdg.generator import GenerationFailure, make_run_id, write_log_line
from sdg.schemas import QAItem, Trace

# ── GenerationFailure model ──────────────────────────────────────────────────


def test_generation_failure_construction() -> None:
    failure = GenerationFailure(
        trace_id="qa_abc123",
        run_id="run_20260511_120000_a3f1",
        category="plumbing_repair",
        prompt_variant="baseline_v1",
        model="llama-3.3-70b-versatile",
        timestamp=datetime(2026, 5, 11, 12, 0, 0, tzinfo=UTC),
        error="RateLimitError: rate limit exceeded",
    )
    assert failure.generation_success is False
    assert failure.error == "RateLimitError: rate limit exceeded"


def test_generation_failure_serialization() -> None:
    failure = GenerationFailure(
        trace_id="qa_abc123",
        run_id="run_20260511_120000_a3f1",
        category="plumbing_repair",
        prompt_variant="baseline_v1",
        model="llama-3.3-70b-versatile",
        timestamp=datetime(2026, 5, 11, 12, 0, 0, tzinfo=UTC),
        error="timeout",
    )
    data = failure.model_dump(mode="json")
    assert data["generation_success"] is False
    assert isinstance(data["timestamp"], str)


# ── run_id generation ─────────────────────────────────────────────────────────


def test_make_run_id_format() -> None:
    run_id = make_run_id()
    assert run_id.startswith("run_")
    parts = run_id.split("_")
    # run_YYYYMMDD_HHMMSS_xxxx
    assert len(parts) == 4
    assert len(parts[3]) == 4  # hex suffix


def test_make_run_id_uniqueness() -> None:
    ids = {make_run_id() for _ in range(10)}
    # Random suffix should make collisions extremely unlikely
    assert len(ids) >= 2


# ── JSONL log writing ─────────────────────────────────────────────────────────


def _make_qa_item() -> QAItem:
    return QAItem(
        question="How do I fix a leaky faucet?",
        answer="Turn off the water supply, replace the washer, reassemble.",
        equipment_problem="Leaky kitchen faucet",
        tools_required=["adjustable wrench"],
        steps=["Turn off water", "Remove handle", "Replace washer"],
        safety_info="Turn off the water supply before disassembly.",
        tips=["Photo the assembly before taking it apart."],
    )


def _make_trace() -> Trace:
    return Trace(
        trace_id="qa_abc123",
        run_id="run_20260511_120000_a3f1",
        category="plumbing_repair",
        prompt_variant="baseline_v1",
        model="llama-3.3-70b-versatile",
        timestamp=datetime(2026, 5, 11, 12, 0, 0, tzinfo=UTC),
        item=_make_qa_item(),
    )


def test_write_log_line_success(tmp_path: Path) -> None:
    log_file = tmp_path / "test.jsonl"
    trace = _make_trace()
    token_usage = {"prompt_tokens": 100, "completion_tokens": 200}

    with open(log_file, "a") as f:
        write_log_line(f, trace=trace, token_usage=token_usage)

    line = json.loads(log_file.read_text().strip())
    assert line["generation_success"] is True
    assert "trace" in line
    assert line["token_usage"]["prompt_tokens"] == 100
    assert line["trace"]["trace_id"] == "qa_abc123"


def test_write_log_line_failure(tmp_path: Path) -> None:
    log_file = tmp_path / "test.jsonl"
    failure = GenerationFailure(
        trace_id="qa_abc123",
        run_id="run_20260511_120000_a3f1",
        category="plumbing_repair",
        prompt_variant="baseline_v1",
        model="llama-3.3-70b-versatile",
        timestamp=datetime(2026, 5, 11, 12, 0, 0, tzinfo=UTC),
        error="timeout",
    )

    with open(log_file, "a") as f:
        write_log_line(f, failure=failure)

    line = json.loads(log_file.read_text().strip())
    assert line["generation_success"] is False
    assert line["error"] == "timeout"
