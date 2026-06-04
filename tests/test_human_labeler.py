"""Tests for sdg.human_labeler — Step 3 Human Labeling CLI."""

from __future__ import annotations

import json
import random
import re
from datetime import UTC, datetime
from pathlib import Path

import pytest

from sdg.human_labeler import (
    DIMENSION_FIELDS,
    DIMENSION_PROMPTS,
    append_label,
    discover_gated_file,
    format_confirmation_summary,
    format_dimension_prompt,
    format_exit_summary,
    format_full_item,
    format_item_header,
    load_and_validate_traces,
    load_existing_labels,
    parse_yn,
    reconcile_labels,
    rewrite_labels_atomic,
    stratified_sample,
    update_gated_file,
    write_session_log,
)
from sdg.schemas import Category, GateResult, HumanLabel, QAItem, Trace


def _strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences from *text* for test assertions."""
    return re.sub(r"\033\[[0-9;]*m", "", text)


class TestConstants:
    def test_dimension_fields_length(self) -> None:
        assert len(DIMENSION_FIELDS) == 6

    def test_dimension_fields_match_label_model(self) -> None:
        from sdg.schemas import HumanLabel

        for field in DIMENSION_FIELDS:
            assert field in HumanLabel.model_fields

    def test_dimension_prompts_keys_match_fields(self) -> None:
        assert tuple(DIMENSION_PROMPTS.keys()) == DIMENSION_FIELDS

    def test_each_prompt_has_question_and_fail_hint(self) -> None:
        for field, prompt in DIMENSION_PROMPTS.items():
            assert "question" in prompt, f"{field} missing question"
            assert "fail_hint" in prompt, f"{field} missing fail_hint"
            assert "highlight_fields" in prompt, f"{field} missing highlight_fields"


class TestParseYN:
    @pytest.mark.parametrize("raw", ["y", "Y", "yes", "YES", "Yes"])
    def test_yes_inputs(self, raw: str) -> None:
        assert parse_yn(raw) is True

    @pytest.mark.parametrize("raw", ["n", "N", "no", "NO", "No"])
    def test_no_inputs(self, raw: str) -> None:
        assert parse_yn(raw) is False

    def test_quit_input(self) -> None:
        assert parse_yn("q") == "quit"
        assert parse_yn("Q") == "quit"

    @pytest.mark.parametrize("raw", ["", "maybe", "1", "0", "yep", "nah"])
    def test_invalid_inputs(self, raw: str) -> None:
        assert parse_yn(raw) is None


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_qa_item() -> QAItem:
    return QAItem(
        question="My faucet drips — how do I fix it?",
        answer="A" * 250,
        equipment_problem="Kitchen faucet dripping",
        tools_required=["adjustable wrench", "pipe tape"],
        steps=["Step one", "Step two", "Step three"],
        safety_info="Turn off both hot and cold water supply valves beneath the sink before work.",
        tips=["Take a photo before disassembly to remember the order."],
    )


# ---------------------------------------------------------------------------
# TestFormatItemHeader
# ---------------------------------------------------------------------------


class TestFormatItemHeader:
    def test_contains_item_position(self) -> None:
        result = format_item_header(3, 20, "plumbing_repair", "qa_c368c75f")
        assert "Item 3/20" in result

    def test_contains_category(self) -> None:
        result = format_item_header(3, 20, "plumbing_repair", "qa_c368c75f")
        assert "plumbing_repair" in result

    def test_contains_trace_id(self) -> None:
        result = format_item_header(3, 20, "plumbing_repair", "qa_c368c75f")
        assert "qa_c368c75f" in result

    def test_contains_rubric(self) -> None:
        result = _strip_ansi(format_item_header(3, 20, "plumbing_repair", "qa_c368c75f"))
        assert "D1=answer" in result
        assert "D6=tips" in result


# ---------------------------------------------------------------------------
# TestFormatFullItem
# ---------------------------------------------------------------------------


class TestFormatFullItem:
    def test_contains_all_field_labels(self, sample_qa_item: QAItem) -> None:
        result = _strip_ansi(format_full_item(sample_qa_item))
        for label in [
            "Question:",
            "Problem:",
            "Answer:",
            "Steps:",
            "Tools:",
            "Safety:",
            "Tips:",
        ]:
            assert label in result, f"Missing label: {label!r}"

    def test_steps_are_numbered(self, sample_qa_item: QAItem) -> None:
        result = format_full_item(sample_qa_item)
        assert "1. Step one" in result
        assert "2. Step two" in result
        assert "3. Step three" in result


# ---------------------------------------------------------------------------
# TestFormatDimensionPrompt
# ---------------------------------------------------------------------------


class TestFormatDimensionPrompt:
    def test_shows_question_not_field_content(self, sample_qa_item: QAItem) -> None:
        result = _strip_ansi(format_dimension_prompt("safety_specificity", sample_qa_item))
        # Should contain the dimension question, not the field content
        assert "specific hazard" in result
        # Field content should NOT be reprinted in the prompt
        assert sample_qa_item.safety_info not in result

    def test_shows_dimension_label(self, sample_qa_item: QAItem) -> None:
        result = _strip_ansi(format_dimension_prompt("tool_realism", sample_qa_item))
        assert "D3" in result
        assert "Tool Realism" in result

    def test_shows_fail_hint(self, sample_qa_item: QAItem) -> None:
        result = _strip_ansi(format_dimension_prompt("tip_usefulness", sample_qa_item))
        assert "merely restate" in result

    def test_shows_progress_bar(self, sample_qa_item: QAItem) -> None:
        progress = {"answer_completeness": True, "safety_specificity": False}
        result = _strip_ansi(format_dimension_prompt("tool_realism", sample_qa_item, progress))
        assert "D3" in result

    def test_ends_with_yn_prompt(self, sample_qa_item: QAItem) -> None:
        for dim_field in DIMENSION_FIELDS:
            result = format_dimension_prompt(dim_field, sample_qa_item)
            assert result.rstrip().endswith(
                "[y/n]:"
            ), f"{dim_field} prompt does not end with [y/n]:"


class TestFormatFullItemHighlighting:
    def test_highlight_fields_get_highlight_color(self, sample_qa_item: QAItem) -> None:
        result = format_full_item(
            sample_qa_item, item_color="\033[36m", highlight_fields=("safety_info",)
        )
        # Highlighted field should use the highlight escape code
        assert "\033[1;93m" in result
        assert sample_qa_item.safety_info in _strip_ansi(result)

    def test_non_highlighted_fields_use_item_color(self, sample_qa_item: QAItem) -> None:
        result = format_full_item(sample_qa_item, item_color="\033[36m", highlight_fields=("tips",))
        plain = _strip_ansi(result)
        # Question should still appear (not highlighted)
        assert sample_qa_item.question in plain
        # Tips content should appear (highlighted)
        assert "Take a photo" in plain


# ---------------------------------------------------------------------------
# TestFormatConfirmationSummary
# ---------------------------------------------------------------------------


class TestFormatConfirmationSummary:
    def test_all_pass(self) -> None:
        dims = {field: True for field in DIMENSION_FIELDS}
        result = _strip_ansi(format_confirmation_summary(dims))
        assert "PASS (0 dims failed)" in result
        for _field in DIMENSION_FIELDS:
            assert "PASS" in result

    def test_mixed_shows_fail_count(self) -> None:
        dims = {field: (i % 2 == 0) for i, field in enumerate(DIMENSION_FIELDS)}
        result = _strip_ansi(format_confirmation_summary(dims))
        assert "FAIL (3 dims failed)" in result
        assert "[Enter] next item" in result
        assert "[r] re-label this item" in result
        assert "[q] save & quit" in result


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _make_trace(
    trace_id: str,
    category: Category = "plumbing_repair",
    passed: bool = True,
    human_label: HumanLabel | None = None,
) -> Trace:
    return Trace(
        trace_id=trace_id,
        run_id="run_test",
        category=category,
        prompt_variant="baseline_v0",
        model="test-model",
        timestamp=datetime.now(UTC),
        item=QAItem(
            question="Test question?",
            answer="A" * 250,
            equipment_problem="Test problem",
            tools_required=["wrench"],
            steps=["Step 1", "Step 2", "Step 3"],
            safety_info="Turn off the water supply before starting any plumbing work.",
            tips=["Take a photo before disassembly to remember reassembly order."],
        ),
        gate_result=GateResult(passed=passed, schema_valid=True),
        human_label=human_label,
    )


def _make_label(trace_id: str, overall: bool = True) -> HumanLabel:
    return HumanLabel(
        trace_id=trace_id,
        timestamp=datetime.now(UTC),
        answer_completeness=overall,
        safety_specificity=overall,
        tool_realism=overall,
        scope_appropriateness=overall,
        context_clarity=overall,
        tip_usefulness=overall,
    )


# ---------------------------------------------------------------------------
# TestDiscoverGatedFile
# ---------------------------------------------------------------------------


class TestDiscoverGatedFile:
    def test_finds_most_recent_gated_file(self, tmp_path: Path) -> None:
        (tmp_path / "run_001_gated.jsonl").write_text("")
        (tmp_path / "run_002_gated.jsonl").write_text("")
        result = discover_gated_file(tmp_path)
        assert result is not None
        assert result.name == "run_002_gated.jsonl"

    def test_returns_none_if_no_gated_files(self, tmp_path: Path) -> None:
        result = discover_gated_file(tmp_path)
        assert result is None

    def test_ignores_non_gated_files(self, tmp_path: Path) -> None:
        (tmp_path / "run_001.jsonl").write_text("")
        (tmp_path / "run_001_gated.jsonl").write_text("")
        result = discover_gated_file(tmp_path)
        assert result is not None
        assert result.name == "run_001_gated.jsonl"


# ---------------------------------------------------------------------------
# TestLoadAndValidateTraces
# ---------------------------------------------------------------------------


class TestLoadAndValidateTraces:
    def test_loads_passed_traces_only(self, tmp_path: Path) -> None:
        passed = _make_trace("t1", passed=True)
        failed = _make_trace("t2", passed=False)
        p = tmp_path / "test_gated.jsonl"
        p.write_text(passed.model_dump_json() + "\n" + failed.model_dump_json() + "\n")
        result = load_and_validate_traces(p)
        assert len(result) == 1
        assert result[0].trace_id == "t1"

    def test_exits_on_zero_passed(self, tmp_path: Path) -> None:
        trace = _make_trace("t1", passed=False)
        p = tmp_path / "test_gated.jsonl"
        p.write_text(trace.model_dump_json() + "\n")
        with pytest.raises(SystemExit) as exc:
            load_and_validate_traces(p)
        assert exc.value.code == 1

    def test_exits_on_corrupt_line(self, tmp_path: Path) -> None:
        p = tmp_path / "test_gated.jsonl"
        p.write_text('{"not_a_trace": true}\n')
        with pytest.raises(SystemExit) as exc:
            load_and_validate_traces(p)
        assert exc.value.code == 1


# ---------------------------------------------------------------------------
# TestLoadExistingLabels
# ---------------------------------------------------------------------------


class TestLoadExistingLabels:
    def test_loads_labels_from_file(self, tmp_path: Path) -> None:
        label = _make_label("t1")
        p = tmp_path / "labels.jsonl"
        p.write_text(label.model_dump_json() + "\n")
        result = load_existing_labels(p)
        assert len(result) == 1
        assert result[0].trace_id == "t1"

    def test_returns_empty_list_if_no_file(self, tmp_path: Path) -> None:
        p = tmp_path / "nonexistent.jsonl"
        result = load_existing_labels(p)
        assert result == []


# ---------------------------------------------------------------------------
# TestReconcileLabels
# ---------------------------------------------------------------------------


class TestReconcileLabels:
    def test_warns_on_orphaned_labels(self, capsys: pytest.CaptureFixture[str]) -> None:
        traces = [_make_trace("t1")]
        labels = [_make_label("t1"), _make_label("t_orphan")]
        reconcile_labels(labels, traces)
        captured = capsys.readouterr()
        assert "t_orphan" in captured.out

    def test_warns_on_phantom_labels(self, capsys: pytest.CaptureFixture[str]) -> None:
        label = _make_label("t1")
        traces = [_make_trace("t1", human_label=label), _make_trace("t2", human_label=label)]
        labels = [_make_label("t1")]  # t2 has human_label set but is not in labels JSONL
        reconcile_labels(labels, traces)
        captured = capsys.readouterr()
        assert "t2" in captured.out

    def test_no_warning_when_clean(self, capsys: pytest.CaptureFixture[str]) -> None:
        traces = [_make_trace("t1"), _make_trace("t2")]
        labels = [_make_label("t1"), _make_label("t2")]
        reconcile_labels(labels, traces)
        captured = capsys.readouterr()
        assert captured.out == ""


# ---------------------------------------------------------------------------
# TestStratifiedSample
# ---------------------------------------------------------------------------


class TestStratifiedSample:
    def test_preserves_category_proportions(self) -> None:
        traces = [_make_trace(f"p{i}", category="plumbing_repair") for i in range(6)] + [
            _make_trace(f"e{i}", category="electrical_repair") for i in range(4)
        ]
        rng = random.Random(42)
        result = stratified_sample(traces, n=5, rng=rng)
        assert len(result) == 5
        cats = [t.category for t in result]
        assert "plumbing_repair" in cats
        assert "electrical_repair" in cats

    def test_warns_when_n_exceeds_total(self, capsys: pytest.CaptureFixture[str]) -> None:
        traces = [_make_trace(f"t{i}") for i in range(3)]
        rng = random.Random(0)
        result = stratified_sample(traces, n=10, rng=rng)
        assert len(result) == 3
        captured = capsys.readouterr()
        assert captured.out != ""

    def test_returns_all_when_n_is_none(self) -> None:
        traces = [_make_trace(f"t{i}") for i in range(5)]
        rng = random.Random(0)
        result = stratified_sample(traces, n=None, rng=rng)
        assert len(result) == 5


# ---------------------------------------------------------------------------
# TestSampleDenominator — regression for --sample N showing wrong total
# ---------------------------------------------------------------------------


class TestSampleDenominator:
    """The item header denominator must reflect sampled count, not all traces.

    Bug: ``total_items = len(traces)`` used all 86 passing traces even when
    ``--sample 20`` reduced ``to_label`` to 20.  The fix computes
    ``total_items = items_skipped_resume + len(to_label)``.
    """

    def test_denominator_matches_sample_size(self) -> None:
        """With 10 traces, 3 already labeled, --sample 4 → denominator is 7."""
        all_traces = [_make_trace(f"t{i}") for i in range(10)]
        already_labeled = [_make_label(f"t{i}") for i in range(3)]
        labeled_ids = {lbl.trace_id for lbl in already_labeled}
        unlabeled = [t for t in all_traces if t.trace_id not in labeled_ids]

        rng = random.Random(42)
        to_label = stratified_sample(unlabeled, n=4, rng=rng)
        items_skipped_resume = len(already_labeled)

        # This is the line that was buggy (used len(all_traces) = 10)
        total_items = items_skipped_resume + len(to_label)

        assert total_items == 7  # 3 resumed + 4 sampled, NOT 10
        header = _strip_ansi(
            format_item_header(
                item_num=items_skipped_resume + 1,
                total=total_items,
                category="plumbing_repair",
                trace_id="t3",
            )
        )
        assert "4/7" in header

    def test_denominator_without_sample(self) -> None:
        """Without --sample, denominator equals total passing traces."""
        all_traces = [_make_trace(f"t{i}") for i in range(10)]
        to_label = stratified_sample(all_traces, n=None, rng=random.Random(0))
        items_skipped_resume = 0

        total_items = items_skipped_resume + len(to_label)
        assert total_items == 10


# ---------------------------------------------------------------------------
# TestAppendLabel
# ---------------------------------------------------------------------------


class TestAppendLabel:
    def test_appends_to_new_file(self, tmp_path: Path) -> None:
        label = _make_label("t1")
        p = tmp_path / "labels.jsonl"
        append_label(label, p)
        lines = p.read_text().splitlines()
        assert len(lines) == 1
        parsed = HumanLabel.model_validate_json(lines[0])
        assert parsed.trace_id == "t1"

    def test_appends_to_existing_file(self, tmp_path: Path) -> None:
        p = tmp_path / "labels.jsonl"
        label1 = _make_label("t1")
        label2 = _make_label("t2")
        append_label(label1, p)
        append_label(label2, p)
        lines = p.read_text().splitlines()
        assert len(lines) == 2
        assert HumanLabel.model_validate_json(lines[0]).trace_id == "t1"
        assert HumanLabel.model_validate_json(lines[1]).trace_id == "t2"


# ---------------------------------------------------------------------------
# TestRewriteLabelsAtomic
# ---------------------------------------------------------------------------


class TestRewriteLabelsAtomic:
    def test_replaces_label_in_two_label_file(self, tmp_path: Path) -> None:
        p = tmp_path / "labels.jsonl"
        label1 = _make_label("t1", overall=True)
        label2 = _make_label("t2", overall=True)
        # Write two labels initially
        p.write_text(label1.model_dump_json() + "\n" + label2.model_dump_json() + "\n")
        # Rewrite with updated label for t1 (overall=False) and same t2
        updated_label1 = _make_label("t1", overall=False)
        rewrite_labels_atomic([updated_label1, label2], p)
        lines = p.read_text().splitlines()
        assert len(lines) == 2
        parsed1 = HumanLabel.model_validate_json(lines[0])
        assert parsed1.trace_id == "t1"
        assert parsed1.answer_completeness is False
        parsed2 = HumanLabel.model_validate_json(lines[1])
        assert parsed2.trace_id == "t2"
        assert parsed2.answer_completeness is True


# ---------------------------------------------------------------------------
# TestUpdateGatedFile
# ---------------------------------------------------------------------------


class TestUpdateGatedFile:
    def test_updates_trace_human_label(self, tmp_path: Path) -> None:
        trace = _make_trace("t1", human_label=None)
        gated_path = tmp_path / "run_gated.jsonl"
        gated_path.write_text(trace.model_dump_json() + "\n")

        label = _make_label("t1")
        update_gated_file(gated_path, [label])

        from sdg.schemas import Trace as TraceModel

        lines = gated_path.read_text().splitlines()
        assert len(lines) == 1
        updated = TraceModel.model_validate_json(lines[0])
        assert updated.trace_id == "t1"
        assert updated.human_label is not None
        assert updated.human_label.trace_id == "t1"

    def test_unmatched_trace_is_unchanged(self, tmp_path: Path) -> None:
        trace1 = _make_trace("t1", human_label=None)
        trace2 = _make_trace("t2", human_label=None)
        gated_path = tmp_path / "run_gated.jsonl"
        gated_path.write_text(trace1.model_dump_json() + "\n" + trace2.model_dump_json() + "\n")
        label = _make_label("t1")
        update_gated_file(gated_path, [label])

        from sdg.schemas import Trace as TraceModel

        lines = gated_path.read_text().splitlines()
        assert len(lines) == 2
        updated_t2 = TraceModel.model_validate_json(lines[1])
        assert updated_t2.human_label is None


# ---------------------------------------------------------------------------
# TestWriteSessionLog
# ---------------------------------------------------------------------------


class TestWriteSessionLog:
    def test_writes_valid_json_with_expected_keys(self, tmp_path: Path) -> None:
        log_path = tmp_path / "logs" / "session.json"
        labels = [_make_label("t1"), _make_label("t2", overall=False)]
        ts_start = datetime.now(UTC)
        ts_end = datetime.now(UTC)

        write_session_log(
            log_path=log_path,
            input_file=tmp_path / "run_gated.jsonl",
            label_file=tmp_path / "labels.jsonl",
            timestamp_start=ts_start,
            timestamp_end=ts_end,
            items_labeled=2,
            items_skipped_resume=0,
            items_total=2,
            labels=labels,
        )

        assert log_path.exists()
        data = json.loads(log_path.read_text())
        assert "items_labeled" in data
        assert "items_total" in data
        assert "per_dim_fail_counts" in data
        assert "mean_seconds_per_item" in data
        assert data["items_labeled"] == 2
        assert data["items_total"] == 2
        # label t2 has all False → all 6 dims fail
        assert data["per_dim_fail_counts"]["answer_completeness"] == 1
        assert data["per_dim_fail_counts"]["safety_specificity"] == 1


# ---------------------------------------------------------------------------
# TestFormatExitSummary
# ---------------------------------------------------------------------------


class TestFormatExitSummary:
    def test_shows_counts_and_pass_rate(self) -> None:
        labels = [_make_label(f"qa_{i}", overall=True) for i in range(3)]
        labels.append(_make_label("qa_fail", overall=False))
        result = format_exit_summary(
            labels=labels,
            items_total=4,
            label_path=Path("data/labels/human_test.jsonl"),
            log_path=Path("logs/step3_test.json"),
        )
        assert "4/4 items labeled" in result
        assert "3 passed" in result
        assert "1 failed" in result
        assert "75.0% pass rate" in result

    def test_omits_zero_fail_dims(self) -> None:
        labels = [_make_label("qa_1", overall=True)]
        result = format_exit_summary(
            labels=labels, items_total=1, label_path=Path("x"), log_path=Path("y")
        )
        assert "Per-dimension" not in result

    def test_partial_exit(self) -> None:
        labels = [_make_label("qa_1")]
        result = format_exit_summary(
            labels=labels, items_total=10, label_path=Path("x"), log_path=Path("y")
        )
        assert "1/10 items labeled" in result
