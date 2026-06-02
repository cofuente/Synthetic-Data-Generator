"""Tests for sdg.analysis — Step 5 metrics computation."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from sdg.schemas import CATEGORIES, Category, GateResult, HumanLabel, JudgeLabel, QAItem, Trace

# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

_TIMESTAMP = datetime(2026, 6, 1, tzinfo=UTC)


def _make_qa_item() -> QAItem:
    return QAItem(
        question="My faucet drips — how do I fix it?",
        answer="Turn off water supply. Remove handle. Replace washer. Reassemble and test.",
        equipment_problem="Kitchen faucet dripping continuously",
        tools_required=["adjustable wrench", "screwdriver"],
        steps=["Turn off water", "Remove handle", "Replace washer"],
        safety_info="Turn off both supply valves beneath the sink before disassembling.",
        tips=["Take a photo before disassembly."],
    )


def _make_trace(trace_id: str, category: Category = "plumbing_repair") -> Trace:
    return Trace(
        trace_id=trace_id,
        run_id="run_test",
        category=category,
        prompt_variant="baseline_v0",
        model="test-model",
        timestamp=_TIMESTAMP,
        item=_make_qa_item(),
        gate_result=GateResult(passed=True, schema_valid=True),
    )


def _make_human_label(trace_id: str, *, d2: bool = True, d6: bool = True) -> HumanLabel:
    return HumanLabel(
        trace_id=trace_id,
        timestamp=_TIMESTAMP,
        answer_completeness=True,
        safety_specificity=d2,
        tool_realism=True,
        scope_appropriateness=True,
        context_clarity=True,
        tip_usefulness=d6,
    )


def _make_judge_label(trace_id: str, *, d2: bool = True, d6: bool = True) -> JudgeLabel:
    return JudgeLabel(
        trace_id=trace_id,
        timestamp=_TIMESTAMP,
        answer_completeness=True,
        safety_specificity=d2,
        tool_realism=True,
        scope_appropriateness=True,
        context_clarity=True,
        tip_usefulness=d6,
        judge_prompt_version="baseline_v0",
        judge_model="test-model",
    )


# ---------------------------------------------------------------------------
# TestLoadLabels
# ---------------------------------------------------------------------------


class TestLoadLabels:
    def test_missing_file_returns_empty(self, tmp_path: Path) -> None:
        from sdg.analysis import load_labels

        nonexistent = tmp_path / "does_not_exist.jsonl"
        result = load_labels(nonexistent, HumanLabel)
        assert result == []

    def test_loads_human_labels(self, tmp_path: Path) -> None:
        from sdg.analysis import load_labels

        label = _make_human_label("qa_001")
        path = tmp_path / "human.jsonl"
        path.write_text(label.model_dump_json() + "\n")

        result = load_labels(path, HumanLabel)
        assert len(result) == 1
        assert result[0].trace_id == "qa_001"
        assert isinstance(result[0], HumanLabel)

    def test_loads_judge_labels(self, tmp_path: Path) -> None:
        from sdg.analysis import load_labels

        label = _make_judge_label("qa_002")
        path = tmp_path / "judge.jsonl"
        path.write_text(label.model_dump_json() + "\n")

        result = load_labels(path, JudgeLabel)
        assert len(result) == 1
        assert result[0].trace_id == "qa_002"
        assert isinstance(result[0], JudgeLabel)

    def test_skips_malformed_lines_with_warning(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from sdg.analysis import load_labels

        label = _make_human_label("qa_good")
        path = tmp_path / "mixed.jsonl"
        path.write_text(
            label.model_dump_json()
            + "\n"
            + '{"bad": "json no model fields"}\n'
            + label.model_dump_json()
            + "\n"
        )

        result = load_labels(path, HumanLabel)
        # Only the 2 valid lines loaded
        assert len(result) == 2
        captured = capsys.readouterr()
        assert "WARNING" in captured.out or "WARNING" in captured.err


# ---------------------------------------------------------------------------
# TestBuildAnalysisDf
# ---------------------------------------------------------------------------


class TestBuildAnalysisDf:
    def test_merges_on_trace_id(self) -> None:
        import math

        from sdg.analysis import build_analysis_df

        traces = [_make_trace("qa_001"), _make_trace("qa_002")]
        human_labels = [_make_human_label("qa_001")]  # only qa_001 labeled
        judge_labels: list[JudgeLabel] = []

        df = build_analysis_df(traces, human_labels, judge_labels)

        assert len(df) == 2
        row_001 = df[df["trace_id"] == "qa_001"].iloc[0]
        row_002 = df[df["trace_id"] == "qa_002"].iloc[0]

        # qa_001 has human label — dim should be True
        assert bool(row_001["human_safety_specificity"]) is True
        # qa_002 has no human label — dim should be NaN
        assert math.isnan(float(row_002["human_safety_specificity"]))

    def test_includes_category_and_gate(self) -> None:
        from sdg.analysis import build_analysis_df

        traces = [_make_trace("qa_001", category="electrical_repair")]
        df = build_analysis_df(traces, [], [])

        assert "category" in df.columns
        assert "gate_passed" in df.columns
        assert df.iloc[0]["category"] == "electrical_repair"
        assert bool(df.iloc[0]["gate_passed"]) is True


# ---------------------------------------------------------------------------
# TestComputeDimensionPassRates
# ---------------------------------------------------------------------------


class TestComputeDimensionPassRates:
    def test_all_pass(self) -> None:
        from sdg.analysis import build_analysis_df, compute_dimension_pass_rates

        traces = [_make_trace("qa_001"), _make_trace("qa_002")]
        human_labels = [
            _make_human_label("qa_001", d2=True, d6=True),
            _make_human_label("qa_002", d2=True, d6=True),
        ]
        df = build_analysis_df(traces, human_labels, [])

        rates = compute_dimension_pass_rates(df, "human")
        for v in rates.values():
            assert v == 1.0

    def test_partial_fail(self) -> None:
        from sdg.analysis import build_analysis_df, compute_dimension_pass_rates

        traces = [_make_trace("qa_001"), _make_trace("qa_002")]
        human_labels = [
            _make_human_label("qa_001", d2=True, d6=True),
            _make_human_label("qa_002", d2=False, d6=True),
        ]
        df = build_analysis_df(traces, human_labels, [])

        rates = compute_dimension_pass_rates(df, "human")
        # d2 (safety_specificity) — 1 pass, 1 fail → 0.5
        assert rates["safety_specificity"] == pytest.approx(0.5)
        # d1, d3, d4, d5, d6 — all 2/2
        assert rates["answer_completeness"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# TestComputeAgreement
# ---------------------------------------------------------------------------


class TestComputeAgreement:
    def test_perfect_agreement(self) -> None:
        from sdg.analysis import build_analysis_df, compute_agreement

        traces = [_make_trace("qa_001"), _make_trace("qa_002")]
        human_labels = [_make_human_label("qa_001"), _make_human_label("qa_002")]
        judge_labels = [_make_judge_label("qa_001"), _make_judge_label("qa_002")]
        df = build_analysis_df(traces, human_labels, judge_labels)

        agreement = compute_agreement(df)
        for dim_data in agreement.values():
            assert dim_data["raw"] == pytest.approx(1.0)

    def test_disagreement(self) -> None:
        from sdg.analysis import build_analysis_df, compute_agreement

        traces = [_make_trace("qa_001"), _make_trace("qa_002")]
        human_labels = [
            _make_human_label("qa_001", d2=True),
            _make_human_label("qa_002", d2=True),
        ]
        judge_labels = [
            _make_judge_label("qa_001", d2=False),
            _make_judge_label("qa_002", d2=False),
        ]
        df = build_analysis_df(traces, human_labels, judge_labels)

        agreement = compute_agreement(df)
        # d2 should have raw=0.0 (all disagree)
        assert agreement["safety_specificity"]["raw"] == pytest.approx(0.0)

    def test_kappa_none_when_zero_variance(self) -> None:
        """When all agree and one labeler has zero variance, kappa is None."""
        from sdg.analysis import build_analysis_df, compute_agreement

        # Both labelers give all True for d2 → pe = 1.0, kappa undefined
        traces = [_make_trace("qa_001"), _make_trace("qa_002")]
        human_labels = [
            _make_human_label("qa_001", d2=True),
            _make_human_label("qa_002", d2=True),
        ]
        judge_labels = [
            _make_judge_label("qa_001", d2=True),
            _make_judge_label("qa_002", d2=True),
        ]
        df = build_analysis_df(traces, human_labels, judge_labels)

        agreement = compute_agreement(df)
        # When pe == 1.0, kappa is None
        assert agreement["safety_specificity"]["kappa"] is None


# ---------------------------------------------------------------------------
# TestComputeGateStats
# ---------------------------------------------------------------------------


class TestComputeGateStats:
    def test_gate_stats_counts(self) -> None:
        from sdg.analysis import compute_gate_stats

        traces = [
            _make_trace("qa_001", category="plumbing_repair"),
            _make_trace("qa_002", category="plumbing_repair"),
            _make_trace("qa_003", category="electrical_repair"),
        ]
        # gate_result.passed = True for all (from _make_trace)
        stats = compute_gate_stats(traces)

        # All 5 categories present (CATEGORIES)
        for cat in CATEGORIES:
            assert cat in stats

        assert stats["plumbing_repair"]["passed"] == 2
        assert stats["plumbing_repair"]["total"] == 2
        assert stats["plumbing_repair"]["rate"] == pytest.approx(1.0)

        assert stats["electrical_repair"]["passed"] == 1
        assert stats["electrical_repair"]["total"] == 1

        # Empty categories have 0 counts
        assert stats["appliance_repair"]["total"] == 0
        assert stats["appliance_repair"]["passed"] == 0

    def test_gate_stats_failed_items(self) -> None:
        from sdg.analysis import compute_gate_stats

        trace_pass = _make_trace("qa_001", category="plumbing_repair")
        trace_fail = Trace(
            trace_id="qa_002",
            run_id="run_test",
            category="plumbing_repair",
            prompt_variant="baseline_v0",
            model="test-model",
            timestamp=_TIMESTAMP,
            item=_make_qa_item(),
            gate_result=GateResult(passed=False, schema_valid=True),
        )
        stats = compute_gate_stats([trace_pass, trace_fail])
        assert stats["plumbing_repair"]["passed"] == 1
        assert stats["plumbing_repair"]["total"] == 2
        assert stats["plumbing_repair"]["rate"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# TestComputeSegmentMetrics
# ---------------------------------------------------------------------------


class TestComputeSegmentMetrics:
    def test_groups_by_category(self) -> None:
        from sdg.analysis import build_analysis_df, compute_segment_metrics

        traces = [
            _make_trace("qa_001", category="plumbing_repair"),
            _make_trace("qa_002", category="plumbing_repair"),
            _make_trace("qa_003", category="electrical_repair"),
        ]
        human_labels = [
            _make_human_label("qa_001"),
            _make_human_label("qa_002"),
            _make_human_label("qa_003"),
        ]
        judge_labels = [
            _make_judge_label("qa_001"),
            _make_judge_label("qa_002"),
            _make_judge_label("qa_003"),
        ]
        df = build_analysis_df(traces, human_labels, judge_labels)

        seg = compute_segment_metrics(df)

        assert "plumbing_repair" in seg
        assert "electrical_repair" in seg
        assert seg["plumbing_repair"]["count"] == 2
        assert seg["electrical_repair"]["count"] == 1
        # Each segment has human_pass_rates and judge_pass_rates
        assert "human_pass_rates" in seg["plumbing_repair"]
        assert "judge_pass_rates" in seg["plumbing_repair"]
        assert "agreement" in seg["plumbing_repair"]


# ---------------------------------------------------------------------------
# TestAnalysisResult
# ---------------------------------------------------------------------------


class TestAnalysisResult:
    def test_serialization_roundtrip(self) -> None:
        from sdg.analysis import AnalysisResult

        result = AnalysisResult(
            variant="baseline_v0",
            run_id="run_20260601",
            timestamp=_TIMESTAMP,
            input_path="/data/generated/baseline.jsonl",
            total_traces=10,
            human_labeled=8,
            judge_labeled=10,
            matched=8,
            dimension_pass_rates_human={"safety_specificity": 0.875},
            dimension_pass_rates_judge={"safety_specificity": 0.9},
            overall_pass_rate_judge=0.7,
            agreement_raw={"safety_specificity": 0.85},
            agreement_kappa={"safety_specificity": None, "answer_completeness": 0.75},
            segment_metrics={"plumbing_repair": {"count": 4}},
            gate_stats={"plumbing_repair": {"passed": 4, "total": 5, "rate": 0.8}},
        )

        json_str = result.model_dump_json()
        reloaded = AnalysisResult.model_validate_json(json_str)

        assert reloaded.variant == "baseline_v0"
        assert reloaded.total_traces == 10
        # None kappa survives roundtrip
        assert reloaded.agreement_kappa["safety_specificity"] is None
        assert reloaded.agreement_kappa["answer_completeness"] == pytest.approx(0.75)
        assert reloaded.timestamp == _TIMESTAMP


# ---------------------------------------------------------------------------
# TestCLI
# ---------------------------------------------------------------------------


class TestCLI:
    def test_default_args(self) -> None:
        from sdg.analysis import _build_parser

        parser = _build_parser()
        args = parser.parse_args([])
        assert args.input_file is None
        assert args.compare is None
        assert args.dry_run is False

    def test_compare_takes_two_paths(self) -> None:
        from sdg.analysis import _build_parser

        parser = _build_parser()
        args = parser.parse_args(["--compare", "a.json", "b.json"])
        assert len(args.compare) == 2
        assert args.compare[0] == Path("a.json")

    def test_input_flag(self) -> None:
        from sdg.analysis import _build_parser

        parser = _build_parser()
        args = parser.parse_args(["--input", "data/test.jsonl"])
        assert args.input_file == Path("data/test.jsonl")
