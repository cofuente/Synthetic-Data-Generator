"""Tests for sdg.quality_gate — checks, dedup, distribution, orchestration."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sdg.quality_gate import (
    AnswerLengthCheck,
    CategoryQuestionTypeDedup,
    CheckResult,
    FuzzyMatchDedup,
    GenericSafetyPhraseCheck,
    GenericTipPhraseCheck,
    SafetyLengthCheck,
    TipLengthCheck,
    ToolRealismCheck,
    discover_input_file,
    print_report,
    run_quality_gate,
)
from sdg.schemas import GateReport, GateResult, QAItem, Trace

# ── Helpers ──────────────────────────────────────────────────────────────────


def _make_item(**overrides: Any) -> QAItem:
    """Build a QAItem with sensible defaults; override any field via kwargs."""
    defaults: dict[str, Any] = {
        "question": "How do I fix a leaky faucet?",
        "answer": "A" * 250,
        "equipment_problem": "Leaky kitchen faucet",
        "tools_required": ["adjustable wrench", "plumber's tape"],
        "steps": [
            "Turn off water supply",
            "Remove faucet handle",
            "Replace the worn washer",
        ],
        "safety_info": "Turn off the water supply at the shutoff valve before "
        "disassembling any plumbing components to avoid flooding.",
        "tips": ["Take a photo of the assembly before disassembly so you can reference it later."],
    }
    defaults.update(overrides)
    return QAItem(**defaults)


# ── CheckResult ──────────────────────────────────────────────────────────────


def test_check_result_is_frozen() -> None:
    cr = CheckResult(name="D1:test", passed=True, detail="")
    assert cr.passed is True
    try:
        cr.name = "changed"  # type: ignore[misc]
        raise AssertionError("Should have raised")
    except AttributeError:
        pass


# ── AnswerLengthCheck (D1) ───────────────────────────────────────────────────


def test_answer_length_check_pass() -> None:
    check = AnswerLengthCheck()
    result = check(_make_item(answer="A" * 200))
    assert result.passed is True
    assert result.detail == ""


def test_answer_length_check_fail() -> None:
    check = AnswerLengthCheck()
    result = check(_make_item(answer="A" * 100))
    assert result.passed is False
    assert result.name == "D1:answer_too_short"
    assert "100" in result.detail
    assert "200" in result.detail


# ── SafetyLengthCheck (D2) ──────────────────────────────────────────────────


def test_safety_length_check_pass() -> None:
    check = SafetyLengthCheck()
    result = check(_make_item(safety_info="S" * 80))
    assert result.passed is True


def test_safety_length_check_fail() -> None:
    check = SafetyLengthCheck()
    result = check(_make_item(safety_info="S" * 50))
    assert result.passed is False
    assert result.name == "D2:safety_info_too_short"
    assert "50" in result.detail


# ── GenericSafetyPhraseCheck (D2) ────────────────────────────────────────────


def test_generic_safety_phrase_pass() -> None:
    check = GenericSafetyPhraseCheck()
    result = check(_make_item(safety_info="Turn off the breaker before touching any wiring."))
    assert result.passed is True


def test_generic_safety_phrase_fail() -> None:
    check = GenericSafetyPhraseCheck()
    result = check(_make_item(safety_info="Be careful when working with electrical components."))
    assert result.passed is False
    assert result.name == "D2:generic_safety_phrase"
    assert "be careful" in result.detail.lower()


def test_generic_safety_phrase_case_insensitive() -> None:
    check = GenericSafetyPhraseCheck()
    result = check(_make_item(safety_info="USE CAUTION when handling sharp tools."))
    assert result.passed is False


# ── ToolRealismCheck (D3) ────────────────────────────────────────────────────


def test_tool_realism_pass() -> None:
    check = ToolRealismCheck()
    result = check(_make_item(tools_required=["adjustable wrench", "screwdriver"]))
    assert result.passed is True


def test_tool_realism_fail() -> None:
    check = ToolRealismCheck()
    result = check(_make_item(tools_required=["professional-grade torque wrench", "screwdriver"]))
    assert result.passed is False
    assert result.name == "D3:unrealistic_tool"
    assert "professional-grade" in result.detail.lower()


def test_tool_realism_specialty() -> None:
    check = ToolRealismCheck()
    result = check(_make_item(tools_required=["specialty pipe cutter"]))
    assert result.passed is False


# ── TipLengthCheck (D6) ─────────────────────────────────────────────────────


def test_tip_length_pass() -> None:
    check = TipLengthCheck()
    result = check(_make_item(tips=["Take a photo before disassembly."]))
    assert result.passed is True


def test_tip_length_fail() -> None:
    check = TipLengthCheck()
    result = check(_make_item(tips=["Use tape."]))
    assert result.passed is False
    assert result.name == "D6:tip_too_short"


def test_tip_length_one_short_of_many() -> None:
    check = TipLengthCheck()
    result = check(
        _make_item(
            tips=[
                "A really great long tip that passes easily.",
                "Short",
            ]
        )
    )
    assert result.passed is False


# ── GenericTipPhraseCheck (D6) ───────────────────────────────────────────────


def test_generic_tip_phrase_pass() -> None:
    check = GenericTipPhraseCheck()
    result = check(_make_item(tips=["Apply plumber's tape to the threaded connections."]))
    assert result.passed is True


def test_generic_tip_phrase_fail() -> None:
    check = GenericTipPhraseCheck()
    result = check(_make_item(tips=["Good luck with your repair!"]))
    assert result.passed is False
    assert result.name == "D6:generic_tip_phrase"
    assert "good luck" in result.detail.lower()


def test_generic_tip_phrase_case_insensitive() -> None:
    check = GenericTipPhraseCheck()
    result = check(_make_item(tips=["TAKE YOUR TIME and be thorough."]))
    assert result.passed is False


# ── Dedup helpers ─────────────────────────────────────────────────────────────


def _ts() -> datetime:
    return datetime(2026, 5, 11, 12, 0, 0, tzinfo=UTC)


def _make_trace(
    trace_id: str = "qa_001",
    category: str = "plumbing_repair",
    question: str = "How do I fix a leaky faucet?",
    **item_overrides: Any,
) -> Trace:
    """Build a Trace with sensible defaults."""
    item = _make_item(question=question, **item_overrides)
    return Trace(
        trace_id=trace_id,
        run_id="run_20260511_120000_a3f1",
        category=category,  # type: ignore[arg-type]
        prompt_variant="baseline_v1",
        model="llama-3.3-70b-versatile",
        timestamp=_ts(),
        item=item,
    )


# ── FuzzyMatchDedup ─────────────────────────────────────────────────────────


def test_fuzzy_dedup_no_duplicates() -> None:
    traces = [
        _make_trace(trace_id="qa_001", question="How do I fix a leaky faucet?"),
        _make_trace(trace_id="qa_002", question="How do I replace a light switch?"),
    ]
    dedup = FuzzyMatchDedup()
    groups = dedup.find_duplicates(traces)
    assert groups == []


def test_fuzzy_dedup_finds_near_duplicates() -> None:
    traces = [
        _make_trace(trace_id="qa_001", question="How do I fix a leaky faucet?"),
        _make_trace(trace_id="qa_002", question="How can I fix my leaky faucet?"),
    ]
    dedup = FuzzyMatchDedup()
    groups = dedup.find_duplicates(traces)
    assert len(groups) == 1
    assert groups[0] == {0, 1}


def test_fuzzy_dedup_respects_threshold() -> None:
    traces = [
        _make_trace(trace_id="qa_001", question="How do I fix a leaky faucet?"),
        _make_trace(
            trace_id="qa_002",
            question="What tools do I need for replacing a toilet flapper?",
        ),
    ]
    dedup = FuzzyMatchDedup(threshold=85)
    groups = dedup.find_duplicates(traces)
    assert groups == []


# ── CategoryQuestionTypeDedup ────────────────────────────────────────────────


def test_category_question_type_under_limit() -> None:
    traces = [
        _make_trace(trace_id="qa_001", question="How do I fix a faucet?"),
        _make_trace(trace_id="qa_002", question="How do I fix a toilet?"),
        _make_trace(trace_id="qa_003", question="How do I fix a pipe?"),
    ]
    dedup = CategoryQuestionTypeDedup(max_per_group=3)
    groups = dedup.find_duplicates(traces)
    assert groups == []


def test_category_question_type_over_limit() -> None:
    traces = [
        _make_trace(
            trace_id=f"qa_{i:03d}",
            category="plumbing_repair",
            question=f"How do I fix problem {i}?",
        )
        for i in range(5)
    ]
    dedup = CategoryQuestionTypeDedup(max_per_group=3)
    groups = dedup.find_duplicates(traces)
    assert len(groups) == 1
    flagged = groups[0]
    assert 3 in flagged
    assert 4 in flagged
    assert 0 not in flagged


def test_category_question_type_different_categories() -> None:
    traces = [
        _make_trace(trace_id="qa_001", category="plumbing_repair", question="How fix?"),
        _make_trace(trace_id="qa_002", category="plumbing_repair", question="How fix 2?"),
        _make_trace(trace_id="qa_003", category="plumbing_repair", question="How fix 3?"),
        _make_trace(
            trace_id="qa_004",
            category="electrical_repair",
            question="How do I fix a switch?",
        ),
    ]
    dedup = CategoryQuestionTypeDedup(max_per_group=3)
    groups = dedup.find_duplicates(traces)
    assert groups == []


# ── run_quality_gate orchestrator ────────────────────────────────────────────


def test_gate_all_pass() -> None:
    """Good items across 5 categories should all pass."""
    traces = []
    categories = [
        "appliance_repair",
        "electrical_repair",
        "general_home_repair",
        "hvac_maintenance",
        "plumbing_repair",
    ]
    for i, cat in enumerate(categories):
        for j in range(4):
            traces.append(
                _make_trace(
                    trace_id=f"qa_{i}_{j}",
                    category=cat,
                    question=f"How do I fix {cat} problem {j}?",
                )
            )

    result_traces, report = run_quality_gate(traces)
    assert report.total_items == 20
    assert report.passed_items > 0
    assert report.gate_pass is True
    for t in result_traces:
        assert t.gate_result is not None


def test_gate_drops_bad_safety() -> None:
    """Item with generic safety phrase should fail D2 check."""
    traces = [
        _make_trace(
            trace_id="qa_001",
            safety_info="Be careful when working on this.",
        ),
    ]
    result_traces, report = run_quality_gate(traces)
    failed = [t for t in result_traces if t.gate_result and not t.gate_result.passed]
    assert len(failed) == 1
    checks = failed[0].gate_result.checks_failed  # type: ignore[union-attr]
    assert "D2:generic_safety_phrase" in checks


def test_gate_drops_short_answer() -> None:
    """Item with answer under 200 chars should fail D1 check."""
    traces = [_make_trace(trace_id="qa_001", answer="Short answer.")]
    result_traces, report = run_quality_gate(traces)
    failed = [t for t in result_traces if t.gate_result and not t.gate_result.passed]
    assert len(failed) == 1
    checks = failed[0].gate_result.checks_failed  # type: ignore[union-attr]
    assert "D1:answer_too_short" in checks


def test_gate_dedup_removes_duplicates() -> None:
    """Near-duplicate questions should be deduplicated."""
    traces = [
        _make_trace(trace_id="qa_001", question="How do I fix a leaky faucet?"),
        _make_trace(trace_id="qa_002", question="How can I fix my leaky faucet?"),
    ]
    _, report = run_quality_gate(traces)
    assert report.duplicates_removed >= 1


def test_gate_idempotency_skips_already_gated() -> None:
    """Traces with pre-existing gate_result should be skipped."""
    trace = _make_trace(trace_id="qa_001")
    trace = trace.model_copy(update={"gate_result": GateResult(passed=True, schema_valid=True)})
    result_traces, report = run_quality_gate([trace])
    assert report.skipped_already_gated == 1
    assert report.total_items == 0


def test_gate_empty_input() -> None:
    """Empty input should produce an empty report, not crash."""
    result_traces, report = run_quality_gate([])
    assert result_traces == []
    assert report.total_items == 0
    assert report.gate_pass is False


def test_gate_no_mutation() -> None:
    """Input traces should not be mutated."""
    original = _make_trace(trace_id="qa_001")
    assert original.gate_result is None
    run_quality_gate([original])
    assert original.gate_result is None


# ── discover_input_file ──────────────────────────────────────────────────────


def test_discover_input_file(tmp_path: Path) -> None:
    gen_dir = tmp_path / "data" / "generated"
    gen_dir.mkdir(parents=True)
    (gen_dir / "baseline_v1_run_20260511_100000_aaaa.jsonl").write_text("{}", encoding="utf-8")
    (gen_dir / "baseline_v1_run_20260511_120000_bbbb.jsonl").write_text("{}", encoding="utf-8")
    (gen_dir / "baseline_v1_run_20260511_120000_bbbb_gated.jsonl").write_text(
        "{}", encoding="utf-8"
    )

    result = discover_input_file(gen_dir)
    assert result is not None
    assert result.name == "baseline_v1_run_20260511_120000_bbbb.jsonl"


def test_discover_input_file_empty(tmp_path: Path) -> None:
    gen_dir = tmp_path / "data" / "generated"
    gen_dir.mkdir(parents=True)
    result = discover_input_file(gen_dir)
    assert result is None


# ── print_report ─────────────────────────────────────────────────────────────


def test_print_report_no_crash(capsys: Any) -> None:
    """print_report should produce output without crashing."""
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
        per_category_counts={"appliance_repair": 11, "plumbing_repair": 10},
        distribution_pass=True,
        gate_pass=True,
    )
    print_report(report)
    captured = capsys.readouterr()
    assert "Quality Gate Report" in captured.out
    assert "52" in captured.out
    assert "PASS" in captured.out
    assert "Skipped" not in captured.out


def test_print_report_shows_skipped_when_nonzero(capsys: Any) -> None:
    report = GateReport(
        run_id="run_1",
        prompt_variant="baseline_v1",
        model="llama-3.3-70b-versatile",
        input_file="test.jsonl",
        timestamp=_ts(),
        total_items=50,
        passed_items=45,
        failed_items=5,
        duplicates_removed=0,
        skipped_already_gated=10,
        per_check_drop_counts={},
        per_category_counts={},
        distribution_pass=True,
        gate_pass=True,
    )
    print_report(report)
    captured = capsys.readouterr()
    assert "Skipped" in captured.out
    assert "10" in captured.out
