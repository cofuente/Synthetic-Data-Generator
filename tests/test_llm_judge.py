"""Tests for sdg.llm_judge — Step 4 LLM-as-Judge pure functions."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import openai
import pytest
from instructor.core import InstructorRetryException
from pydantic import ValidationError

from sdg.llm_judge import (
    JudgeResponse,
    append_judge_label,
    extract_judge_label,
    format_exit_summary,
    format_item_for_judge,
    judge_item,
    load_existing_judge_labels,
    rewrite_judge_labels_atomic,
)
from sdg.schemas import Category, GateResult, JudgeLabel, QAItem, Trace

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

REASONING_OK = "This is a sufficiently long reasoning string."


def _make_judge_response(**overrides: object) -> JudgeResponse:
    """Return a JudgeResponse with all dimensions passing by default."""
    defaults: dict[str, object] = {
        "d1_reasoning": REASONING_OK,
        "d1_answer_completeness": True,
        "d2_reasoning": REASONING_OK,
        "d2_safety_specificity": True,
        "d3_reasoning": REASONING_OK,
        "d3_tool_realism": True,
        "d4_reasoning": REASONING_OK,
        "d4_scope_appropriateness": True,
        "d5_reasoning": REASONING_OK,
        "d5_context_clarity": True,
        "d6_reasoning": REASONING_OK,
        "d6_tip_usefulness": True,
    }
    defaults.update(overrides)
    return JudgeResponse(**defaults)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_qa_item() -> QAItem:
    return QAItem(
        question="My kitchen faucet drips — how do I fix it?",
        answer="Replace the worn washer inside the faucet handle to stop the drip.",
        equipment_problem="Kitchen faucet dripping continuously",
        tools_required=["adjustable wrench", "flat-head screwdriver", "pipe tape"],
        steps=[
            "Turn off the water supply valves under the sink.",
            "Remove the faucet handle by unscrewing the retaining screw.",
            "Replace the old washer with a matching new one and reassemble.",
        ],
        safety_info=(
            "Turn off both hot and cold water supply valves beneath the sink "
            "before disassembly to prevent flooding."
        ),
        tips=[
            "Take a photo of the assembly before disassembly to remember reassembly order.",
            "Bring the old washer to the hardware store to match the size exactly.",
        ],
    )


# ---------------------------------------------------------------------------
# TestJudgeResponse
# ---------------------------------------------------------------------------


class TestJudgeResponse:
    def test_valid_response(self) -> None:
        response = _make_judge_response()
        assert response.d1_answer_completeness is True
        assert response.d2_safety_specificity is True
        assert response.d3_tool_realism is True
        assert response.d4_scope_appropriateness is True
        assert response.d5_context_clarity is True
        assert response.d6_tip_usefulness is True

    def test_reasoning_too_short_rejected(self) -> None:
        with pytest.raises(ValidationError):
            _make_judge_response(d1_reasoning="Too short")

    def test_mixed_pass_fail(self) -> None:
        response = _make_judge_response(
            d2_safety_specificity=False,
            d4_scope_appropriateness=False,
        )
        assert response.d1_answer_completeness is True
        assert response.d2_safety_specificity is False
        assert response.d3_tool_realism is True
        assert response.d4_scope_appropriateness is False
        assert response.d5_context_clarity is True
        assert response.d6_tip_usefulness is True


# ---------------------------------------------------------------------------
# TestExtractJudgeLabel
# ---------------------------------------------------------------------------


class TestExtractJudgeLabel:
    def test_all_pass(self) -> None:
        response = _make_judge_response()
        label = extract_judge_label(
            response=response,
            trace_id="qa_abc123",
            prompt_version="judge_v1",
            model="openai/gpt-4o",
        )
        assert isinstance(label, JudgeLabel)
        assert label.overall_pass is True
        assert label.labeler == "llm_judge"
        assert label.judge_prompt_version == "judge_v1"
        assert label.judge_model == "openai/gpt-4o"
        assert label.trace_id == "qa_abc123"
        assert label.timestamp is not None

    def test_some_fail(self) -> None:
        response = _make_judge_response(
            d2_safety_specificity=False,
            d6_tip_usefulness=False,
        )
        label = extract_judge_label(
            response=response,
            trace_id="qa_xyz789",
            prompt_version="judge_v1",
            model="openai/gpt-4o",
        )
        assert label.safety_specificity is False
        assert label.tip_usefulness is False
        assert label.overall_pass is False
        # Other dims still pass
        assert label.answer_completeness is True
        assert label.tool_realism is True
        assert label.scope_appropriateness is True
        assert label.context_clarity is True


# ---------------------------------------------------------------------------
# TestFormatItemForJudge
# ---------------------------------------------------------------------------


class TestFormatItemForJudge:
    def test_contains_all_fields(self, sample_qa_item: QAItem) -> None:
        result = format_item_for_judge(sample_qa_item)
        assert "Question:" in result
        assert "Equipment Problem:" in result
        assert "Answer:" in result
        assert "Steps:" in result
        assert "Tools Required:" in result
        assert "Safety Info:" in result
        assert "Tips:" in result

    def test_steps_numbered(self, sample_qa_item: QAItem) -> None:
        result = format_item_for_judge(sample_qa_item)
        assert "1." in result
        assert "2." in result
        assert "3." in result
        # Verify the actual step text appears with numbering
        assert "1. Turn off the water supply valves" in result
        assert "2. Remove the faucet handle" in result
        assert "3. Replace the old washer" in result

    def test_tips_bulleted(self, sample_qa_item: QAItem) -> None:
        result = format_item_for_judge(sample_qa_item)
        assert "- Take a photo of the assembly" in result
        assert "- Bring the old washer" in result

    def test_tools_comma_separated(self, sample_qa_item: QAItem) -> None:
        result = format_item_for_judge(sample_qa_item)
        assert "adjustable wrench, flat-head screwdriver, pipe tape" in result


# ---------------------------------------------------------------------------
# TestJudgeItem
# ---------------------------------------------------------------------------


class TestJudgeItem:
    """Tests for judge_item retry logic and return contract."""

    def _make_mock_completion(
        self, prompt_tokens: int = 500, completion_tokens: int = 200
    ) -> MagicMock:
        """Return a mock completion object with usage attributes."""
        completion = MagicMock()
        completion.usage.prompt_tokens = prompt_tokens
        completion.usage.completion_tokens = completion_tokens
        return completion

    def test_success(self) -> None:
        """Successful call returns (response, token_usage, None)."""
        judge_response = _make_judge_response()
        mock_completion = self._make_mock_completion(prompt_tokens=500)

        mock_client = MagicMock()
        mock_client.chat.completions.create_with_completion.return_value = (
            judge_response,
            mock_completion,
        )

        response, token_usage, error = judge_item(
            mock_client,
            system_prompt="You are a judge.",
            item_text="Some Q&A item text here.",
            model="openai/gpt-4o",
            temperature=0.0,
            schema_retries=3,
        )

        assert response is not None
        assert isinstance(response, JudgeResponse)
        assert token_usage is not None
        assert token_usage["prompt_tokens"] == 500
        assert error is None

    def test_schema_failure_returns_error(self) -> None:
        """InstructorRetryException is non-retryable; returns (None, None, error)."""
        mock_client = MagicMock()
        mock_client.chat.completions.create_with_completion.side_effect = InstructorRetryException(
            n_attempts=3, messages=[], last_completion=None, total_usage=0
        )

        response, token_usage, error = judge_item(
            mock_client,
            system_prompt="You are a judge.",
            item_text="Some Q&A item text here.",
            model="openai/gpt-4o",
            temperature=0.0,
            schema_retries=3,
        )

        assert response is None
        assert token_usage is None
        assert error is not None
        assert "InstructorRetryException" in error

    @patch("sdg.llm_judge.time.sleep")
    def test_rate_limit_retries(self, mock_sleep: MagicMock) -> None:
        """RateLimitError triggers retry with sleep; second call succeeds."""
        judge_response = _make_judge_response()
        mock_completion = self._make_mock_completion()

        mock_response = MagicMock()
        mock_response.status_code = 429
        mock_response.headers = {}
        mock_response.json.return_value = {"error": {"message": "rate limited"}}
        rate_error = openai.RateLimitError(
            message="rate limited",
            response=mock_response,
            body={"error": {"message": "rate limited"}},
        )

        mock_client = MagicMock()
        mock_client.chat.completions.create_with_completion.side_effect = [
            rate_error,
            (judge_response, mock_completion),
        ]

        response, token_usage, error = judge_item(
            mock_client,
            system_prompt="You are a judge.",
            item_text="Some Q&A item text here.",
            model="openai/gpt-4o",
            temperature=0.0,
            schema_retries=3,
        )

        assert response is not None
        assert error is None
        mock_sleep.assert_called()


# ---------------------------------------------------------------------------
# Helper for file I/O tests
# ---------------------------------------------------------------------------


def _make_judge_label(
    trace_id: str = "qa_test",
    *,
    d2: bool = True,
    d6: bool = True,
) -> JudgeLabel:
    return JudgeLabel(
        trace_id=trace_id,
        timestamp=datetime(2026, 6, 1, tzinfo=UTC),
        answer_completeness=True,
        safety_specificity=d2,
        tool_realism=True,
        scope_appropriateness=True,
        context_clarity=True,
        tip_usefulness=d6,
        labeler="llm_judge",
        judge_prompt_version="baseline_v0",
        judge_model="test-model",
    )


# ---------------------------------------------------------------------------
# TestLoadExistingJudgeLabels
# ---------------------------------------------------------------------------


class TestLoadExistingJudgeLabels:
    def test_missing_file_returns_empty(self, tmp_path: Path) -> None:
        nonexistent = tmp_path / "does_not_exist.jsonl"
        result = load_existing_judge_labels(nonexistent)
        assert result == []

    def test_loads_existing_labels(self, tmp_path: Path) -> None:
        label = _make_judge_label(trace_id="qa_abc")
        jsonl_path = tmp_path / "labels.jsonl"
        jsonl_path.write_text(label.model_dump_json() + "\n")

        result = load_existing_judge_labels(jsonl_path)
        assert len(result) == 1
        assert result[0].trace_id == "qa_abc"


# ---------------------------------------------------------------------------
# TestAppendJudgeLabel
# ---------------------------------------------------------------------------


class TestAppendJudgeLabel:
    def test_creates_and_appends(self, tmp_path: Path) -> None:
        jsonl_path = tmp_path / "labels.jsonl"
        label1 = _make_judge_label(trace_id="qa_001")
        label2 = _make_judge_label(trace_id="qa_002")

        append_judge_label(label1, jsonl_path)
        append_judge_label(label2, jsonl_path)

        lines = [ln for ln in jsonl_path.read_text().splitlines() if ln.strip()]
        assert len(lines) == 2
        assert json.loads(lines[0])["trace_id"] == "qa_001"
        assert json.loads(lines[1])["trace_id"] == "qa_002"


# ---------------------------------------------------------------------------
# TestRewriteJudgeLabelsAtomic
# ---------------------------------------------------------------------------


class TestRewriteJudgeLabelsAtomic:
    def test_atomic_rewrite(self, tmp_path: Path) -> None:
        jsonl_path = tmp_path / "labels.jsonl"
        jsonl_path.write_text("old content\n")

        label1 = _make_judge_label(trace_id="qa_new_001")
        label2 = _make_judge_label(trace_id="qa_new_002")

        rewrite_judge_labels_atomic([label1, label2], jsonl_path)

        lines = [ln for ln in jsonl_path.read_text().splitlines() if ln.strip()]
        assert len(lines) == 2
        assert json.loads(lines[0])["trace_id"] == "qa_new_001"
        assert json.loads(lines[1])["trace_id"] == "qa_new_002"


# ---------------------------------------------------------------------------
# Helper for orchestrator tests
# ---------------------------------------------------------------------------


def _make_trace(trace_id: str, category: Category = "plumbing_repair") -> Trace:
    return Trace(
        trace_id=trace_id,
        run_id="run_test",
        category=category,
        prompt_variant="baseline_v0",
        model="test-model",
        timestamp=datetime(2026, 6, 1, tzinfo=UTC),
        item=QAItem(
            question="My faucet drips — how do I fix it?",
            answer="Turn off water supply. Remove handle. Replace washer. Reassemble and test.",
            equipment_problem="Kitchen faucet dripping",
            tools_required=["adjustable wrench", "screwdriver"],
            steps=["Turn off water", "Remove handle", "Replace washer"],
            safety_info="Turn off water supply valves beneath the sink before disassembling.",
            tips=["Take a photo before disassembly."],
        ),
        gate_result=GateResult(passed=True, schema_valid=True),
    )


# ---------------------------------------------------------------------------
# TestFormatExitSummary
# ---------------------------------------------------------------------------


class TestFormatExitSummary:
    def test_basic_summary(self, tmp_path: Path) -> None:
        """2 labels (1 all-pass, 1 with d2=False d6=False). Verify key lines."""
        label_path = tmp_path / "judge_labels.jsonl"
        log_path = tmp_path / "step4.jsonl"

        label_all_pass = _make_judge_label(trace_id="qa_001", d2=True, d6=True)
        label_partial = _make_judge_label(trace_id="qa_002", d2=False, d6=False)
        labels = [label_all_pass, label_partial]

        result = format_exit_summary(
            labels=labels,
            elapsed_secs=42.5,
            total_tokens=1200,
            label_path=label_path,
            log_path=log_path,
        )

        assert "2 judged" in result
        assert "1 passed" in result
        assert "1 failed" in result
        assert "D2 pass rate: 50.0%" in result
        assert "Elapsed:" in result
        assert "Total tokens:" in result

    def test_all_pass(self, tmp_path: Path) -> None:
        """2 all-pass labels. Verify '2 passed' and '0 failed'."""
        label_path = tmp_path / "judge_labels.jsonl"
        log_path = tmp_path / "step4.jsonl"

        labels = [
            _make_judge_label(trace_id="qa_001"),
            _make_judge_label(trace_id="qa_002"),
        ]

        result = format_exit_summary(
            labels=labels,
            elapsed_secs=20.0,
            total_tokens=800,
            label_path=label_path,
            log_path=log_path,
        )

        assert "2 passed" in result
        assert "0 failed" in result


# ---------------------------------------------------------------------------
# TestRunJudgeResume
# ---------------------------------------------------------------------------


class TestRunJudgeResume:
    def test_skips_already_judged(self, tmp_path: Path) -> None:
        """Write one existing label; filter traces [qa_001, qa_002] → only qa_002 remains."""
        label_path = tmp_path / "judge_baseline_v0_run_test.jsonl"

        # Write one existing label for qa_001
        existing_label = _make_judge_label(trace_id="qa_001")
        label_path.write_text(existing_label.model_dump_json() + "\n")

        # Load existing labels
        existing = load_existing_judge_labels(label_path)
        assert len(existing) == 1

        # Build two traces
        traces = [_make_trace("qa_001"), _make_trace("qa_002")]

        # Filter: skip already judged
        labeled_ids = {lbl.trace_id for lbl in existing}
        unlabeled = [t for t in traces if t.trace_id not in labeled_ids]

        assert len(unlabeled) == 1
        assert unlabeled[0].trace_id == "qa_002"


# ---------------------------------------------------------------------------
# TestCLI
# ---------------------------------------------------------------------------


class TestCLI:
    def test_default_args(self) -> None:
        from sdg.llm_judge import _build_parser

        parser = _build_parser()
        args = parser.parse_args([])
        assert args.input_file is None
        assert args.variant == "baseline_v0"
        assert args.force is False
        assert args.dry_run is False

    def test_all_flags(self) -> None:
        from sdg.llm_judge import _build_parser

        parser = _build_parser()
        args = parser.parse_args(
            [
                "--input",
                "data/test.jsonl",
                "--variant",
                "revised_v1",
                "--force",
                "--dry-run",
            ]
        )
        assert args.input_file == Path("data/test.jsonl")
        assert args.variant == "revised_v1"
        assert args.force is True
        assert args.dry_run is True
