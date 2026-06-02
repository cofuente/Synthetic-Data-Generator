"""Tests for sdg.iteration — Step 6 models, logging, confusion matrix, failing examples."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from sdg.schemas import GateResult, HumanLabel, JudgeLabel, QAItem, Trace

# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

_TIMESTAMP = datetime(2026, 6, 1, tzinfo=UTC)


def _make_qa_item() -> QAItem:
    return QAItem(
        question="My faucet drips — how do I fix it?",
        answer="Turn off water. Remove handle. Replace washer. Reassemble.",
        equipment_problem="Kitchen faucet dripping",
        tools_required=["adjustable wrench", "screwdriver"],
        steps=["Turn off water", "Remove handle", "Replace washer"],
        safety_info="Turn off water supply valves before disassembling.",
        tips=["Take a photo before disassembly."],
    )


def _make_trace(trace_id: str, category: str = "plumbing_repair") -> Trace:
    return Trace(
        trace_id=trace_id,
        run_id="run_test",
        category=category,  # type: ignore[arg-type]
        prompt_variant="baseline_v0",
        model="test-model",
        timestamp=_TIMESTAMP,
        item=_make_qa_item(),
        gate_result=GateResult(passed=True, schema_valid=True),
    )


def _make_human_label(trace_id: str, *, d2: bool = True) -> HumanLabel:
    return HumanLabel(
        trace_id=trace_id,
        timestamp=_TIMESTAMP,
        answer_completeness=True,
        safety_specificity=d2,
        tool_realism=True,
        scope_appropriateness=True,
        context_clarity=True,
        tip_usefulness=True,
    )


def _make_judge_label(trace_id: str, *, d2: bool = True) -> JudgeLabel:
    return JudgeLabel(
        trace_id=trace_id,
        timestamp=_TIMESTAMP,
        answer_completeness=True,
        safety_specificity=d2,
        tool_realism=True,
        scope_appropriateness=True,
        context_clarity=True,
        tip_usefulness=True,
        judge_prompt_version="baseline_v0",
        judge_model="test-model",
    )


# ---------------------------------------------------------------------------
# TestIterationRecord
# ---------------------------------------------------------------------------


class TestIterationRecord:
    def test_serialization_roundtrip(self) -> None:
        from sdg.iteration import IterationRecord

        record = IterationRecord(
            iteration=1,
            date="2026-06-01",
            phase="baseline",
            change="Initial baseline run",
            hypothesis="Judge will agree with human >=80% on D2",
            metrics_path="/logs/step5_baseline_v0_run001.json",
            agreement_raw={"safety_specificity": 0.75, "answer_completeness": 0.90},
            failure_rate=0.25,
            improvement_ratio=None,
            decision="Phase A needed: D2 below threshold",
        )

        json_str = record.model_dump_json()
        reloaded = IterationRecord.model_validate_json(json_str)

        assert reloaded.iteration == 1
        assert reloaded.phase == "baseline"
        assert reloaded.change == "Initial baseline run"
        assert reloaded.hypothesis == "Judge will agree with human >=80% on D2"
        assert reloaded.failure_rate == pytest.approx(0.25)
        assert reloaded.improvement_ratio is None
        assert reloaded.agreement_raw is not None
        assert reloaded.agreement_raw["safety_specificity"] == pytest.approx(0.75)
        assert reloaded.decision == "Phase A needed: D2 below threshold"

    def test_optional_fields_default_none(self) -> None:
        from sdg.iteration import IterationRecord

        record = IterationRecord(
            iteration=2,
            date="2026-06-02",
            phase="A",
            change="Revised judge prompt for D2",
            decision="Continue Phase A",
        )

        assert record.hypothesis is None
        assert record.metrics_path is None
        assert record.agreement_raw is None
        assert record.failure_rate is None
        assert record.improvement_ratio is None


# ---------------------------------------------------------------------------
# TestPhaseAResult
# ---------------------------------------------------------------------------


class TestPhaseAResult:
    def test_serialization_roundtrip(self) -> None:
        from sdg.iteration import PhaseAResult

        result = PhaseAResult(
            calibrated=False,
            iterations_so_far=2,
            miscalibrated_dims=["safety_specificity", "tip_usefulness"],
            agreement_raw={"safety_specificity": 0.70, "answer_completeness": 0.85},
            judge_variant="baseline_v1",
            metrics_path="/logs/step5_baseline_v1_run002.json",
        )

        json_str = result.model_dump_json()
        reloaded = PhaseAResult.model_validate_json(json_str)

        assert reloaded.calibrated is False
        assert reloaded.iterations_so_far == 2
        assert reloaded.miscalibrated_dims == ["safety_specificity", "tip_usefulness"]
        assert reloaded.agreement_raw["safety_specificity"] == pytest.approx(0.70)
        assert reloaded.judge_variant == "baseline_v1"


# ---------------------------------------------------------------------------
# TestPhaseBResult
# ---------------------------------------------------------------------------


class TestPhaseBResult:
    def test_serialization_roundtrip(self) -> None:
        from sdg.iteration import PhaseBResult

        result = PhaseBResult(
            baseline_variant="baseline_v2",
            baseline_failure_rate=0.30,
            worst_segment="plumbing_repair",
            worst_dimension="safety_specificity",
            corrected_variant="corrected_v1",
            corrected_failure_rate=0.18,
            improvement_ratio=0.40,
            target_met=True,
        )

        json_str = result.model_dump_json()
        reloaded = PhaseBResult.model_validate_json(json_str)

        assert reloaded.baseline_variant == "baseline_v2"
        assert reloaded.baseline_failure_rate == pytest.approx(0.30)
        assert reloaded.worst_segment == "plumbing_repair"
        assert reloaded.corrected_failure_rate == pytest.approx(0.18)
        assert reloaded.improvement_ratio == pytest.approx(0.40)
        assert reloaded.target_met is True

    def test_optional_corrected_fields_none(self) -> None:
        from sdg.iteration import PhaseBResult

        result = PhaseBResult(
            baseline_variant="baseline_v2",
            baseline_failure_rate=0.30,
            target_met=False,
        )

        assert result.worst_segment is None
        assert result.worst_dimension is None
        assert result.corrected_variant is None
        assert result.corrected_failure_rate is None
        assert result.improvement_ratio is None


# ---------------------------------------------------------------------------
# TestNextIterationNumber
# ---------------------------------------------------------------------------


class TestNextIterationNumber:
    def test_starts_at_1_when_file_missing(self, tmp_path: Path) -> None:
        from sdg.iteration import next_iteration_number

        json_path = tmp_path / "iterations.json"
        assert next_iteration_number(json_path) == 1

    def test_starts_at_1_when_file_empty(self, tmp_path: Path) -> None:
        from sdg.iteration import next_iteration_number

        json_path = tmp_path / "iterations.json"
        json_path.write_text("[]")
        assert next_iteration_number(json_path) == 1

    def test_starts_at_1_when_file_blank(self, tmp_path: Path) -> None:
        from sdg.iteration import next_iteration_number

        json_path = tmp_path / "iterations.json"
        json_path.write_text("")
        assert next_iteration_number(json_path) == 1

    def test_increments_from_existing(self, tmp_path: Path) -> None:
        from sdg.iteration import next_iteration_number

        json_path = tmp_path / "iterations.json"
        records = [
            {
                "iteration": 1,
                "date": "2026-06-01",
                "phase": "baseline",
                "change": "x",
                "decision": "y",
            },
            {"iteration": 2, "date": "2026-06-02", "phase": "A", "change": "z", "decision": "w"},
        ]
        json_path.write_text(json.dumps(records))
        assert next_iteration_number(json_path) == 3

    def test_handles_non_sequential_iterations(self, tmp_path: Path) -> None:
        from sdg.iteration import next_iteration_number

        json_path = tmp_path / "iterations.json"
        records = [
            {"iteration": 5, "date": "2026-06-01", "phase": "B", "change": "x", "decision": "y"}
        ]
        json_path.write_text(json.dumps(records))
        assert next_iteration_number(json_path) == 6


# ---------------------------------------------------------------------------
# TestAppendIteration
# ---------------------------------------------------------------------------


class TestAppendIteration:
    def _make_record(self, n: int = 1, **kwargs: Any) -> Any:
        from sdg.iteration import IterationRecord

        defaults: dict[str, Any] = {
            "iteration": n,
            "date": "2026-06-01",
            "phase": "baseline",
            "change": f"Change {n}",
            "decision": f"Decision {n}",
        }
        defaults.update(kwargs)
        return IterationRecord(**defaults)

    def test_creates_files_if_missing(self, tmp_path: Path) -> None:
        from sdg.iteration import append_iteration

        md_path = tmp_path / "logs" / "iterations.md"
        json_path = tmp_path / "logs" / "iterations.json"

        record = self._make_record(1, hypothesis="Test hypothesis")
        append_iteration(record, md_path=md_path, json_path=json_path)

        # Both files must exist
        assert md_path.exists()
        assert json_path.exists()

        # Markdown content
        md_text = md_path.read_text()
        assert "### Iteration 1: Change 1" in md_text
        assert "2026-06-01" in md_text
        assert "baseline" in md_text
        assert "Test hypothesis" in md_text
        assert "Decision 1" in md_text

        # JSON content
        records_json: list[dict[str, Any]] = json.loads(json_path.read_text())
        assert len(records_json) == 1
        assert records_json[0]["iteration"] == 1
        assert records_json[0]["phase"] == "baseline"

    def test_appends_to_existing(self, tmp_path: Path) -> None:
        from sdg.iteration import append_iteration

        md_path = tmp_path / "iterations.md"
        json_path = tmp_path / "iterations.json"

        record1 = self._make_record(1)
        record2 = self._make_record(2, phase="A", change="Revised D2 prompt")

        append_iteration(record1, md_path=md_path, json_path=json_path)
        append_iteration(record2, md_path=md_path, json_path=json_path)

        # Markdown has both entries
        md_text = md_path.read_text()
        assert "### Iteration 1:" in md_text
        assert "### Iteration 2:" in md_text

        # JSON has both records
        records_json = json.loads(json_path.read_text())
        assert len(records_json) == 2
        assert records_json[0]["iteration"] == 1
        assert records_json[1]["iteration"] == 2
        assert records_json[1]["change"] == "Revised D2 prompt"

    def test_failure_rate_and_improvement_in_markdown(self, tmp_path: Path) -> None:
        from sdg.iteration import append_iteration

        md_path = tmp_path / "iterations.md"
        json_path = tmp_path / "iterations.json"

        record = self._make_record(1, failure_rate=0.25, improvement_ratio=0.40)
        append_iteration(record, md_path=md_path, json_path=json_path)

        md_text = md_path.read_text()
        assert "failure_rate=0.250" in md_text
        assert "improvement_ratio=0.400" in md_text

    def test_no_result_line_when_rates_absent(self, tmp_path: Path) -> None:
        from sdg.iteration import append_iteration

        md_path = tmp_path / "iterations.md"
        json_path = tmp_path / "iterations.json"

        record = self._make_record(1)  # no failure_rate or improvement_ratio
        append_iteration(record, md_path=md_path, json_path=json_path)

        md_text = md_path.read_text()
        assert "Result" not in md_text

    def test_uses_default_paths(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """append_iteration uses LOG_DIR / iterations.{md,json} by default."""
        import sdg.iteration as iter_mod

        monkeypatch.setattr(iter_mod, "LOG_DIR", tmp_path)

        record = self._make_record(1)
        iter_mod.append_iteration(record)

        assert (tmp_path / "iterations.md").exists()
        assert (tmp_path / "iterations.json").exists()


# ---------------------------------------------------------------------------
# TestComputeDimensionConfusion
# ---------------------------------------------------------------------------


class TestComputeDimensionConfusion:
    def test_perfect_agreement_all_pass(self) -> None:
        from sdg.analysis import build_analysis_df
        from sdg.iteration import compute_dimension_confusion

        traces = [_make_trace("qa_001"), _make_trace("qa_002")]
        human_labels = [_make_human_label("qa_001", d2=True), _make_human_label("qa_002", d2=True)]
        judge_labels = [_make_judge_label("qa_001", d2=True), _make_judge_label("qa_002", d2=True)]
        df = build_analysis_df(traces, human_labels, judge_labels)

        result = compute_dimension_confusion(df, "safety_specificity")

        assert result["both_pass"] == 2
        assert result["judge_fail_human_pass"] == 0
        assert result["judge_pass_human_fail"] == 0
        assert result["both_fail"] == 0

    def test_judge_too_strict(self) -> None:
        """Judge fails when human passes (false negative / judge over-strict)."""
        from sdg.analysis import build_analysis_df
        from sdg.iteration import compute_dimension_confusion

        traces = [_make_trace("qa_001"), _make_trace("qa_002")]
        # Human passes both; judge fails both
        human_labels = [_make_human_label("qa_001", d2=True), _make_human_label("qa_002", d2=True)]
        judge_labels = [
            _make_judge_label("qa_001", d2=False),
            _make_judge_label("qa_002", d2=False),
        ]
        df = build_analysis_df(traces, human_labels, judge_labels)

        result = compute_dimension_confusion(df, "safety_specificity")

        assert result["both_pass"] == 0
        assert result["judge_fail_human_pass"] == 2  # judge too strict
        assert result["judge_pass_human_fail"] == 0
        assert result["both_fail"] == 0

    def test_judge_too_lenient(self) -> None:
        """Judge passes when human fails (false positive / judge too lenient)."""
        from sdg.analysis import build_analysis_df
        from sdg.iteration import compute_dimension_confusion

        traces = [_make_trace("qa_001")]
        human_labels = [_make_human_label("qa_001", d2=False)]
        judge_labels = [_make_judge_label("qa_001", d2=True)]
        df = build_analysis_df(traces, human_labels, judge_labels)

        result = compute_dimension_confusion(df, "safety_specificity")

        assert result["judge_pass_human_fail"] == 1
        assert result["judge_fail_human_pass"] == 0
        assert result["both_pass"] == 0
        assert result["both_fail"] == 0

    def test_both_fail(self) -> None:
        from sdg.analysis import build_analysis_df
        from sdg.iteration import compute_dimension_confusion

        traces = [_make_trace("qa_001")]
        human_labels = [_make_human_label("qa_001", d2=False)]
        judge_labels = [_make_judge_label("qa_001", d2=False)]
        df = build_analysis_df(traces, human_labels, judge_labels)

        result = compute_dimension_confusion(df, "safety_specificity")

        assert result["both_fail"] == 1
        assert result["both_pass"] == 0

    def test_skips_na_rows(self) -> None:
        """Rows missing human or judge label are excluded from totals."""
        from sdg.analysis import build_analysis_df
        from sdg.iteration import compute_dimension_confusion

        # qa_001 has both labels; qa_002 has only human (judge missing)
        traces = [_make_trace("qa_001"), _make_trace("qa_002")]
        human_labels = [_make_human_label("qa_001", d2=True), _make_human_label("qa_002", d2=True)]
        judge_labels = [_make_judge_label("qa_001", d2=True)]  # qa_002 judge missing
        df = build_analysis_df(traces, human_labels, judge_labels)

        result = compute_dimension_confusion(df, "safety_specificity")

        # Only qa_001 matched
        assert result["both_pass"] == 1
        total = sum(result.values())
        assert total == 1

    def test_returns_zeros_for_missing_column(self) -> None:
        import pandas as pd

        from sdg.iteration import compute_dimension_confusion

        df = pd.DataFrame({"trace_id": ["qa_001"], "category": ["plumbing_repair"]})
        result = compute_dimension_confusion(df, "safety_specificity")

        assert result == {
            "both_pass": 0,
            "judge_fail_human_pass": 0,
            "judge_pass_human_fail": 0,
            "both_fail": 0,
        }


# ---------------------------------------------------------------------------
# TestGetFailingExamples
# ---------------------------------------------------------------------------


class TestGetFailingExamples:
    def test_returns_failing_items(self) -> None:
        from sdg.iteration import get_failing_examples

        traces = [_make_trace("qa_001", category="plumbing_repair")]
        judge_labels = [_make_judge_label("qa_001", d2=False)]

        results = get_failing_examples(
            traces, judge_labels, "plumbing_repair", "safety_specificity"
        )

        assert len(results) == 1
        assert results[0]["trace_id"] == "qa_001"
        assert results[0]["judge_verdict"] is False
        assert results[0]["field_name"] == "safety_info"
        # The safety_info from _make_qa_item
        assert "Turn off water supply valves" in results[0]["field_value"]

    def test_respects_limit(self) -> None:
        from sdg.iteration import get_failing_examples

        traces = [_make_trace(f"qa_{i:03d}", category="plumbing_repair") for i in range(10)]
        judge_labels = [_make_judge_label(f"qa_{i:03d}", d2=False) for i in range(10)]

        results = get_failing_examples(
            traces, judge_labels, "plumbing_repair", "safety_specificity", limit=3
        )

        assert len(results) == 3
        for r in results:
            assert r["judge_verdict"] is False

    def test_excludes_passing_items(self) -> None:
        from sdg.iteration import get_failing_examples

        traces = [
            _make_trace("qa_001", category="plumbing_repair"),
            _make_trace("qa_002", category="plumbing_repair"),
        ]
        judge_labels = [
            _make_judge_label("qa_001", d2=False),  # fails D2
            _make_judge_label("qa_002", d2=True),  # passes D2
        ]

        results = get_failing_examples(
            traces, judge_labels, "plumbing_repair", "safety_specificity"
        )

        assert len(results) == 1
        assert results[0]["trace_id"] == "qa_001"

    def test_maps_dim_to_correct_field(self) -> None:
        from sdg.iteration import get_failing_examples

        traces = [_make_trace("qa_001", category="plumbing_repair")]
        # Test tool_realism → tools_required
        judge_labels_tool = [
            JudgeLabel(
                trace_id="qa_001",
                timestamp=_TIMESTAMP,
                answer_completeness=True,
                safety_specificity=True,
                tool_realism=False,  # failing dim
                scope_appropriateness=True,
                context_clarity=True,
                tip_usefulness=True,
                judge_prompt_version="baseline_v0",
                judge_model="test-model",
            )
        ]

        results = get_failing_examples(traces, judge_labels_tool, "plumbing_repair", "tool_realism")

        assert len(results) == 1
        assert results[0]["field_name"] == "tools_required"
        # tools_required is a list → joined with "; "
        assert "adjustable wrench" in results[0]["field_value"]
        assert "screwdriver" in results[0]["field_value"]

    def test_truncates_long_field_values(self) -> None:
        from sdg.iteration import get_failing_examples
        from sdg.schemas import QAItem

        long_answer = "A" * 200
        long_item = QAItem(
            question="Short question?",
            answer=long_answer,
            equipment_problem="Problem",
            tools_required=["wrench"],
            steps=["Step 1", "Step 2", "Step 3"],
            safety_info="Short safety.",
            tips=["Short tip."],
        )
        trace = Trace(
            trace_id="qa_long",
            run_id="run_test",
            category="plumbing_repair",
            prompt_variant="baseline_v0",
            model="test-model",
            timestamp=_TIMESTAMP,
            item=long_item,
            gate_result=GateResult(passed=True, schema_valid=True),
        )

        # Use answer_completeness (→ "answer") with a failing label
        judge_label_fail = JudgeLabel(
            trace_id="qa_long",
            timestamp=_TIMESTAMP,
            answer_completeness=False,
            safety_specificity=True,
            tool_realism=True,
            scope_appropriateness=True,
            context_clarity=True,
            tip_usefulness=True,
            judge_prompt_version="baseline_v0",
            judge_model="test-model",
        )

        results = get_failing_examples(
            [trace], [judge_label_fail], "plumbing_repair", "answer_completeness"
        )

        assert len(results) == 1
        # Must be truncated: 120 chars + "..."
        assert results[0]["field_value"].endswith("...")
        assert len(results[0]["field_value"]) == 123  # 120 + len("...")

    def test_filters_by_segment(self) -> None:
        from sdg.iteration import get_failing_examples

        traces = [
            _make_trace("qa_plumb", category="plumbing_repair"),
            _make_trace("qa_elec", category="electrical_repair"),
        ]
        judge_labels = [
            _make_judge_label("qa_plumb", d2=False),
            _make_judge_label("qa_elec", d2=False),
        ]

        results = get_failing_examples(
            traces, judge_labels, "plumbing_repair", "safety_specificity"
        )

        # Only the plumbing trace should appear
        assert len(results) == 1
        assert results[0]["trace_id"] == "qa_plumb"

    def test_returns_empty_for_no_failures(self) -> None:
        from sdg.iteration import get_failing_examples

        traces = [_make_trace("qa_001", category="plumbing_repair")]
        # Judge passes D2
        judge_labels = [_make_judge_label("qa_001", d2=True)]

        results = get_failing_examples(
            traces, judge_labels, "plumbing_repair", "safety_specificity"
        )

        assert results == []

    def test_tip_usefulness_joins_list(self) -> None:
        from sdg.iteration import get_failing_examples

        traces = [_make_trace("qa_001", category="plumbing_repair")]
        judge_label = JudgeLabel(
            trace_id="qa_001",
            timestamp=_TIMESTAMP,
            answer_completeness=True,
            safety_specificity=True,
            tool_realism=True,
            scope_appropriateness=True,
            context_clarity=True,
            tip_usefulness=False,
            judge_prompt_version="baseline_v0",
            judge_model="test-model",
        )

        results = get_failing_examples(traces, [judge_label], "plumbing_repair", "tip_usefulness")

        assert len(results) == 1
        assert results[0]["field_name"] == "tips"
        # tips is a list → joined with "; "
        assert "Take a photo before disassembly" in results[0]["field_value"]


# ---------------------------------------------------------------------------
# _make_analysis_result helper
# ---------------------------------------------------------------------------


def _make_analysis_result(
    *,
    variant: str = "baseline_v0",
    overall_pass: float = 0.65,
    segment_metrics: dict[str, dict[str, object]] | None = None,
    gate_stats: dict[str, dict[str, object]] | None = None,
) -> Any:
    """Build a minimal AnalysisResult for testing Phase A and Phase B functions."""
    from datetime import UTC, datetime

    from sdg.analysis import DIMENSION_FIELDS, AnalysisResult

    # Default segment_metrics: plumbing_repair all 1.0; general_home_repair d2=0.0 rest=0.5
    if segment_metrics is None:
        plumbing_judge = {dim: 1.0 for dim in DIMENSION_FIELDS}
        general_judge = {
            dim: (0.0 if dim == "safety_specificity" else 0.5) for dim in DIMENSION_FIELDS
        }
        segment_metrics = {
            "plumbing_repair": {
                "count": 12,
                "human_pass_rates": {dim: 1.0 for dim in DIMENSION_FIELDS},
                "judge_pass_rates": plumbing_judge,
                "agreement": {dim: {"raw": 1.0, "kappa": 1.0} for dim in DIMENSION_FIELDS},
            },
            "general_home_repair": {
                "count": 12,
                "human_pass_rates": {dim: 0.5 for dim in DIMENSION_FIELDS},
                "judge_pass_rates": general_judge,
                "agreement": {dim: {"raw": 0.75, "kappa": 0.5} for dim in DIMENSION_FIELDS},
            },
        }

    # Default gate_stats: all categories 5/12
    if gate_stats is None:
        gate_stats = {
            cat: {"passed": 5, "total": 12, "rate": 5 / 12}
            for cat in [
                "appliance_repair",
                "electrical_repair",
                "general_home_repair",
                "hvac_maintenance",
                "plumbing_repair",
            ]
        }

    all_ones = {dim: 1.0 for dim in DIMENSION_FIELDS}
    agreement_raw = {dim: 0.85 for dim in DIMENSION_FIELDS}
    agreement_kappa: dict[str, float | None] = {dim: 0.7 for dim in DIMENSION_FIELDS}

    return AnalysisResult(
        variant=variant,
        run_id="run_test001",
        timestamp=datetime(2026, 6, 1, tzinfo=UTC),
        input_path="/fake/path/baseline_v0_gated.jsonl",
        total_traces=60,
        human_labeled=60,
        judge_labeled=60,
        matched=60,
        dimension_pass_rates_human=all_ones,
        dimension_pass_rates_judge={dim: overall_pass for dim in DIMENSION_FIELDS},
        overall_pass_rate_judge=overall_pass,
        agreement_raw=agreement_raw,
        agreement_kappa=agreement_kappa,
        segment_metrics=segment_metrics,
        gate_stats=gate_stats,
    )


# ---------------------------------------------------------------------------
# TestDiagnosePhaseA
# ---------------------------------------------------------------------------


class TestDiagnosePhaseA:
    def test_already_calibrated(self, tmp_path: Any) -> None:
        """All dims above threshold → calibrated=True, no miscalibrated_dims."""
        from sdg.iteration import _diagnose_phase_a

        json_path = tmp_path / "iterations.json"
        agreement_raw = {
            "answer_completeness": 0.90,
            "safety_specificity": 0.85,
            "tool_realism": 0.88,
            "scope_appropriateness": 0.82,
            "context_clarity": 0.91,
            "tip_usefulness": 0.80,
        }

        result = _diagnose_phase_a(
            agreement_raw, "baseline_v0", "/fake/metrics.json", json_path=json_path
        )

        assert result.calibrated is True
        assert result.miscalibrated_dims == []
        assert result.judge_variant == "baseline_v0"
        assert result.iterations_so_far == 0

    def test_detects_miscalibrated(self, tmp_path: Any) -> None:
        """Dims below 0.80 appear in miscalibrated_dims and calibrated is False."""
        from sdg.iteration import _diagnose_phase_a

        json_path = tmp_path / "iterations.json"
        agreement_raw = {
            "answer_completeness": 0.90,
            "safety_specificity": 0.62,  # below threshold
            "tool_realism": 0.75,  # below threshold
            "scope_appropriateness": 0.82,
            "context_clarity": 0.91,
            "tip_usefulness": 0.80,  # exactly at threshold → passes
        }

        result = _diagnose_phase_a(
            agreement_raw, "baseline_v1", "/fake/metrics.json", json_path=json_path
        )

        assert result.calibrated is False
        assert "safety_specificity" in result.miscalibrated_dims
        assert "tool_realism" in result.miscalibrated_dims
        assert "answer_completeness" not in result.miscalibrated_dims
        assert "tip_usefulness" not in result.miscalibrated_dims
        assert result.judge_variant == "baseline_v1"

    def test_iterations_so_far_counts_existing(self, tmp_path: Any) -> None:
        """iterations_so_far reflects records already written."""
        import json as _json

        from sdg.iteration import _diagnose_phase_a

        json_path = tmp_path / "iterations.json"
        records = [
            {
                "iteration": 1,
                "date": "2026-06-01",
                "phase": "baseline",
                "change": "x",
                "decision": "y",
            },
            {"iteration": 2, "date": "2026-06-02", "phase": "A", "change": "z", "decision": "w"},
        ]
        json_path.write_text(_json.dumps(records))

        agreement_raw = {
            dim: 0.90
            for dim in [
                "answer_completeness",
                "safety_specificity",
                "tool_realism",
                "scope_appropriateness",
                "context_clarity",
                "tip_usefulness",
            ]
        }

        result = _diagnose_phase_a(
            agreement_raw, "baseline_v0", "/fake/metrics.json", json_path=json_path
        )

        assert result.iterations_so_far == 2


# ---------------------------------------------------------------------------
# TestDiagnosePhaseB
# ---------------------------------------------------------------------------


class TestDiagnosePhaseB:
    def test_finds_worst_segment(self) -> None:
        """_diagnose_phase_b identifies the segment with the lowest average judge pass rate."""
        from sdg.iteration import _diagnose_phase_b

        # general_home_repair has d2=0.0, rest=0.5 → lower average than plumbing (all 1.0)
        baseline = _make_analysis_result(overall_pass=0.65)

        result = _diagnose_phase_b(baseline)

        assert result.worst_segment == "general_home_repair"
        assert result.target_met is False

    def test_worst_dimension_within_segment(self) -> None:
        """worst_dimension is the lowest-rate dim in the worst segment."""
        from sdg.iteration import _diagnose_phase_b

        baseline = _make_analysis_result(overall_pass=0.65)
        result = _diagnose_phase_b(baseline)

        # In general_home_repair, safety_specificity=0.0 is the lowest
        assert result.worst_dimension == "safety_specificity"

    def test_baseline_failure_rate(self) -> None:
        """baseline_failure_rate is 1 - overall_pass_rate_judge."""
        from sdg.iteration import _diagnose_phase_b

        baseline = _make_analysis_result(overall_pass=0.65)
        result = _diagnose_phase_b(baseline)

        assert result.baseline_failure_rate == pytest.approx(0.35)

    def test_empty_segment_metrics(self) -> None:
        """With no segment data, returns a result with None worst fields."""
        from sdg.iteration import _diagnose_phase_b

        baseline = _make_analysis_result(overall_pass=0.70, segment_metrics={})
        result = _diagnose_phase_b(baseline)

        assert result.worst_segment is None
        assert result.worst_dimension is None
        assert result.target_met is False


# ---------------------------------------------------------------------------
# TestComputeImprovement
# ---------------------------------------------------------------------------


class TestComputeImprovement:
    def test_improvement_ratio(self) -> None:
        """Basic improvement ratio: (0.35 - 0.05) / 0.35 ≈ 0.857."""
        from sdg.iteration import _compute_improvement

        ratio = _compute_improvement(0.35, 0.05)
        assert ratio == pytest.approx(0.857, rel=1e-3)

    def test_target_met(self) -> None:
        """Improvement >= 0.80 means the target is met."""
        from sdg.iteration import IMPROVEMENT_TARGET, _compute_improvement

        ratio = _compute_improvement(0.35, 0.05)
        assert ratio >= IMPROVEMENT_TARGET

    def test_target_not_met(self) -> None:
        """Marginal improvement < 0.80 does not meet target."""
        from sdg.iteration import IMPROVEMENT_TARGET, _compute_improvement

        # (0.35 - 0.25) / 0.35 ≈ 0.286 < 0.80
        ratio = _compute_improvement(0.35, 0.25)
        assert ratio < IMPROVEMENT_TARGET

    def test_zero_baseline_returns_zero(self) -> None:
        """If baseline_fail <= 0, return 0.0 to avoid division by zero."""
        from sdg.iteration import _compute_improvement

        assert _compute_improvement(0.0, 0.0) == pytest.approx(0.0)
        assert _compute_improvement(-0.1, 0.0) == pytest.approx(0.0)

    def test_perfect_correction(self) -> None:
        """If corrected failure drops to 0.0, ratio is 1.0."""
        from sdg.iteration import _compute_improvement

        assert _compute_improvement(0.50, 0.0) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# TestCLI
# ---------------------------------------------------------------------------


class TestCLI:
    def test_phase_a_subcommand(self) -> None:
        from sdg.iteration import _build_parser

        parser = _build_parser()
        args = parser.parse_args(["phase-a", "--input", "data/test.jsonl"])
        assert args.subcommand == "phase-a"
        assert args.input_file == Path("data/test.jsonl")

    def test_phase_b_subcommand(self) -> None:
        from sdg.iteration import _build_parser

        parser = _build_parser()
        args = parser.parse_args(["phase-b", "--baseline", "logs/base.json"])
        assert args.subcommand == "phase-b"
        assert args.baseline == Path("logs/base.json")
        assert args.corrected is None

    def test_phase_b_with_corrected(self) -> None:
        from sdg.iteration import _build_parser

        parser = _build_parser()
        args = parser.parse_args(["phase-b", "--baseline", "base.json", "--corrected", "corr.json"])
        assert args.corrected == Path("corr.json")

    def test_status_subcommand(self) -> None:
        from sdg.iteration import _build_parser

        parser = _build_parser()
        args = parser.parse_args(["status"])
        assert args.subcommand == "status"

    def test_decision_override(self) -> None:
        from sdg.iteration import _build_parser

        parser = _build_parser()
        args = parser.parse_args(["phase-a", "--input", "test.jsonl", "--decision", "Custom note"])
        assert args.decision == "Custom note"


# ---------------------------------------------------------------------------
# TestFormatStatus
# ---------------------------------------------------------------------------


class TestFormatStatus:
    def test_empty_log(self, tmp_path: Path) -> None:
        from sdg.iteration import format_status

        text = format_status(tmp_path / "nonexistent.json")
        assert "No iterations logged" in text

    def test_with_entries(self, tmp_path: Path) -> None:
        from sdg.iteration import IterationRecord, append_iteration, format_status

        json_path = tmp_path / "iterations.json"
        md_path = tmp_path / "iterations.md"
        rec = IterationRecord(
            iteration=1,
            date="2026-06-02",
            phase="baseline",
            change="Initial",
            hypothesis=None,
            metrics_path=None,
            agreement_raw=None,
            failure_rate=0.05,
            improvement_ratio=None,
            decision="Calibrated",
        )
        append_iteration(rec, md_path=md_path, json_path=json_path)
        text = format_status(json_path)
        assert "#1" in text
        assert "baseline" in text
