"""Step 6: Iteration — Judge Calibration (Phase A) & Generator Correction (Phase B)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel

from sdg.analysis import DIMENSION_FIELDS, DIMENSION_SHORT, AnalysisResult
from sdg.config import AGREEMENT_THRESHOLD, DATA_DIR, DEFAULT_JUDGE_VARIANT, LOG_DIR
from sdg.schemas import JudgeLabel, Trace

# ---------------------------------------------------------------------------
# Dimension → QAItem field mapping
# ---------------------------------------------------------------------------

DIM_TO_ITEM_FIELD: dict[str, str] = {
    "answer_completeness": "answer",
    "safety_specificity": "safety_info",
    "tool_realism": "tools_required",
    "scope_appropriateness": "answer",
    "context_clarity": "question",
    "tip_usefulness": "tips",
}

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class IterationRecord(BaseModel):
    """Single iteration log entry written to iterations.md and iterations.json."""

    iteration: int
    date: str
    phase: str  # "baseline" | "A" | "B"
    change: str
    hypothesis: str | None = None
    metrics_path: str | None = None
    agreement_raw: dict[str, float] | None = None
    failure_rate: float | None = None
    improvement_ratio: float | None = None
    decision: str


class PhaseAResult(BaseModel):
    """Output of a Phase A judge calibration run."""

    calibrated: bool
    iterations_so_far: int
    miscalibrated_dims: list[str]
    agreement_raw: dict[str, float]
    judge_variant: str
    metrics_path: str


class PhaseBResult(BaseModel):
    """Output of a Phase B generator correction run."""

    baseline_variant: str
    baseline_failure_rate: float
    worst_segment: str | None = None
    worst_dimension: str | None = None
    corrected_variant: str | None = None
    corrected_failure_rate: float | None = None
    improvement_ratio: float | None = None
    target_met: bool


# ---------------------------------------------------------------------------
# Iteration number helpers
# ---------------------------------------------------------------------------


def next_iteration_number(json_path: Path) -> int:
    """Return the next iteration number by reading iterations.json.

    Reads all existing iteration records and returns max(iteration) + 1.
    Returns 1 if the file does not exist or contains no records.

    Args:
        json_path: Path to the iterations.json file.

    Returns:
        Next iteration number (1-based).
    """
    if not json_path.exists():
        return 1

    try:
        text = json_path.read_text().strip()
        if not text:
            return 1
        records: list[dict[str, Any]] = json.loads(text)
        if not records:
            return 1
        return max(int(r["iteration"]) for r in records) + 1
    except (json.JSONDecodeError, KeyError, ValueError):
        return 1


# ---------------------------------------------------------------------------
# Append iteration record to Markdown + JSON logs
# ---------------------------------------------------------------------------


def append_iteration(
    record: IterationRecord,
    *,
    md_path: Path | None = None,
    json_path: Path | None = None,
) -> None:
    """Append an IterationRecord to both the Markdown and JSON log files.

    Creates the files if they do not exist. The JSON file stores an array of
    record dicts (read existing, append, write back). The Markdown file
    receives a human-readable entry.

    Args:
        record: The IterationRecord to append.
        md_path: Path to the Markdown log. Defaults to LOG_DIR/iterations.md.
        json_path: Path to the JSON log. Defaults to LOG_DIR/iterations.json.
    """
    if md_path is None:
        md_path = LOG_DIR / "iterations.md"
    if json_path is None:
        json_path = LOG_DIR / "iterations.json"

    # Ensure parent directories exist
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    # --- Markdown ---
    lines: list[str] = []
    lines.append(f"\n### Iteration {record.iteration}: {record.change}\n")
    lines.append(f"- **Date:** {record.date}\n")
    lines.append(f"- **Phase:** {record.phase}\n")
    lines.append(f"- **Change:** {record.change}\n")
    if record.hypothesis is not None:
        lines.append(f"- **Hypothesis:** {record.hypothesis}\n")

    # Result block
    result_parts: list[str] = []
    if record.failure_rate is not None:
        result_parts.append(f"failure_rate={record.failure_rate:.3f}")
    if record.improvement_ratio is not None:
        result_parts.append(f"improvement_ratio={record.improvement_ratio:.3f}")
    if result_parts:
        lines.append(f"- **Result:** {', '.join(result_parts)}\n")

    lines.append(f"- **Decision:** {record.decision}\n")

    with md_path.open("a", encoding="utf-8") as fh:
        fh.writelines(lines)

    # --- JSON ---
    existing: list[dict[str, Any]] = []
    if json_path.exists():
        try:
            text = json_path.read_text().strip()
            if text:
                existing = json.loads(text)
        except (json.JSONDecodeError, ValueError):
            existing = []

    existing.append(record.model_dump())
    json_path.write_text(json.dumps(existing, indent=2))


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------


def compute_dimension_confusion(df: pd.DataFrame, dim: str) -> dict[str, int]:
    """Compute a 2x2 confusion matrix between human and judge labels for one dimension.

    Compares ``human_{dim}`` vs ``judge_{dim}`` columns, dropping rows where
    either value is NA.

    Args:
        df: DataFrame produced by :func:`sdg.analysis.build_analysis_df`.
        dim: Dimension field name (e.g. ``"safety_specificity"``).

    Returns:
        Dict with keys ``both_pass``, ``judge_fail_human_pass``,
        ``judge_pass_human_fail``, ``both_fail``. All zeros if no matched rows.
    """
    zeros: dict[str, int] = {
        "both_pass": 0,
        "judge_fail_human_pass": 0,
        "judge_pass_human_fail": 0,
        "both_fail": 0,
    }

    h_col = f"human_{dim}"
    j_col = f"judge_{dim}"

    if h_col not in df.columns or j_col not in df.columns:
        return zeros

    subset = df[[h_col, j_col]].dropna()
    if len(subset) == 0:
        return zeros

    h = subset[h_col].astype(bool)
    j = subset[j_col].astype(bool)

    return {
        "both_pass": int((h & j).sum()),
        "judge_fail_human_pass": int((h & ~j).sum()),
        "judge_pass_human_fail": int((~h & j).sum()),
        "both_fail": int((~h & ~j).sum()),
    }


# ---------------------------------------------------------------------------
# Failing examples
# ---------------------------------------------------------------------------


def get_failing_examples(
    traces: list[Trace],
    judge_labels: list[JudgeLabel],
    segment: str,
    dim: str,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Return examples where the judge failed a specific dimension in a given segment.

    Filters traces by ``category == segment``, finds judge labels where ``dim``
    is ``False`` for those trace IDs, and returns dicts with the relevant
    QAItem field value.

    Args:
        traces: All Trace objects.
        judge_labels: All JudgeLabel records.
        segment: Category string to filter on (e.g. ``"plumbing_repair"``).
        dim: Dimension field name (e.g. ``"safety_specificity"``).
        limit: Maximum number of examples to return.

    Returns:
        List of dicts, each with keys ``trace_id``, ``field_name``,
        ``field_value``, ``judge_verdict`` (always ``False``).
        Field values > 120 chars are truncated; lists are joined with ``"; "``.
    """
    field_name = DIM_TO_ITEM_FIELD.get(dim, "answer")

    # Build a lookup: trace_id → Trace for the target segment
    segment_traces: dict[str, Trace] = {t.trace_id: t for t in traces if t.category == segment}

    # Build a lookup: trace_id → JudgeLabel for failing dim
    failing_judge: dict[str, JudgeLabel] = {}
    for lbl in judge_labels:
        if lbl.trace_id in segment_traces:
            dim_value: bool = getattr(lbl, dim)
            if not dim_value:
                failing_judge[lbl.trace_id] = lbl

    results: list[dict[str, Any]] = []
    for trace_id, _lbl in list(failing_judge.items()):
        if len(results) >= limit:
            break
        trace = segment_traces[trace_id]
        raw_value: object = getattr(trace.item, field_name)

        # Normalise to string
        if isinstance(raw_value, list):
            field_value: str = "; ".join(str(v) for v in raw_value)
        else:
            field_value = str(raw_value)

        # Truncate
        if len(field_value) > 120:
            field_value = field_value[:120] + "..."

        results.append(
            {
                "trace_id": trace_id,
                "field_name": field_name,
                "field_value": field_value,
                "judge_verdict": False,
            }
        )

    return results


# ---------------------------------------------------------------------------
# Phase B constants
# ---------------------------------------------------------------------------

BASELINE_FAILURE_FLOOR: float = 0.15
IMPROVEMENT_TARGET: float = 0.80
OVERALL_PASS_TARGET: float = 0.80


# ---------------------------------------------------------------------------
# Phase A helpers
# ---------------------------------------------------------------------------


def _diagnose_phase_a(
    agreement_raw: dict[str, float],
    judge_variant: str,
    metrics_path: str,
    *,
    json_path: Path | None = None,
) -> PhaseAResult:
    """Check each dimension against AGREEMENT_THRESHOLD and return PhaseAResult.

    Args:
        agreement_raw: Per-dimension raw agreement floats from AnalysisResult.
        judge_variant: Judge prompt variant string (e.g. "baseline_v0").
        metrics_path: Path string to the metrics JSON written by run_analysis.
        json_path: Override for the iterations JSON path (testing hook).

    Returns:
        PhaseAResult with calibrated=True if all dims are at or above threshold.
    """
    if json_path is None:
        json_path = LOG_DIR / "iterations.json"

    miscalibrated: list[str] = [
        dim for dim in DIMENSION_FIELDS if agreement_raw.get(dim, 0.0) < AGREEMENT_THRESHOLD
    ]

    iterations_so_far = next_iteration_number(json_path) - 1

    return PhaseAResult(
        calibrated=len(miscalibrated) == 0,
        iterations_so_far=iterations_so_far,
        miscalibrated_dims=miscalibrated,
        agreement_raw=agreement_raw,
        judge_variant=judge_variant,
        metrics_path=metrics_path,
    )


def _print_phase_a_report(
    result: PhaseAResult,
    df: pd.DataFrame | None = None,
) -> None:
    """Print the Phase A calibration report to stdout.

    Args:
        result: PhaseAResult from _diagnose_phase_a.
        df: Optional DataFrame used to print per-dimension confusion matrices.
    """
    print()
    print("=" * 60)
    print("Phase A — Judge Calibration")
    print("=" * 60)

    if result.calibrated:
        print("  CALIBRATED — all dimensions >= 80% agreement")
        for dim in DIMENSION_FIELDS:
            short = DIMENSION_SHORT[dim]
            rate = result.agreement_raw.get(dim, 0.0)
            print(f"    {short} {dim}: {rate:.1%}")
    else:
        print(f"  Judge variant: {result.judge_variant}")
        print(f"  Miscalibrated dimensions: {len(result.miscalibrated_dims)}")
        print()
        for dim in result.miscalibrated_dims:
            short = DIMENSION_SHORT[dim]
            rate = result.agreement_raw.get(dim, 0.0)
            dim_label = dim.replace("_", " ").title()
            print(f"  {short} {dim_label} — agreement {rate:.1%}")

            if df is not None:
                matrix = compute_dimension_confusion(df, dim)
                bp = matrix["both_pass"]
                jf_hp = matrix["judge_fail_human_pass"]
                jp_hf = matrix["judge_pass_human_fail"]
                bf = matrix["both_fail"]
                print(f"    Human=PASS, Judge=PASS: {bp}   " f"Human=PASS, Judge=FAIL: {jf_hp}")
                print(f"    Human=FAIL, Judge=PASS: {jp_hf}   " f"Human=FAIL, Judge=FAIL: {bf}")
                if jf_hp > jp_hf:
                    verdict = f"too strict on {short}"
                    detail = f"{jf_hp} items judged FAIL where human judged PASS"
                elif jp_hf > jf_hp:
                    verdict = f"too lenient on {short}"
                    detail = f"{jp_hf} items judged PASS where human judged FAIL"
                else:
                    verdict = f"mixed on {short}"
                    detail = "equal strict/lenient disagreements"
                print(f"    → Judge is {verdict} ({detail})")
            print()

    print()


def run_phase_a(
    input_path: Path,
    judge_variant: str = DEFAULT_JUDGE_VARIANT,
    decision_override: str | None = None,
    *,
    json_path: Path | None = None,
    md_path: Path | None = None,
) -> PhaseAResult:
    """Run Phase A: judge calibration check.

    Loads and analyses traces from *input_path*, diagnoses calibration,
    prints a report, and appends an IterationRecord to the log files.

    Args:
        input_path: Path to the gated JSONL file.
        judge_variant: Judge prompt variant used (default: DEFAULT_JUDGE_VARIANT).
        decision_override: If provided, overrides the auto-generated decision text.
        json_path: Override for the iterations JSON path (testing hook).
        md_path: Override for the iterations Markdown path (testing hook).

    Returns:
        PhaseAResult with calibration diagnostics.
    """
    from sdg.analysis import build_analysis_df, load_labels, run_analysis
    from sdg.human_labeler import load_and_validate_traces
    from sdg.schemas import HumanLabel

    # Run full analysis to get agreement metrics and the metrics path
    analysis_result: AnalysisResult = run_analysis(input_path)

    # Reconstruct metrics path (run_analysis writes it to LOG_DIR)
    metrics_path_pattern = (
        LOG_DIR / f"step5_{analysis_result.variant}_{analysis_result.run_id}.json"
    )
    metrics_path_str = str(metrics_path_pattern)

    # Load traces and labels to build DataFrame for confusion matrices
    traces = load_and_validate_traces(input_path)
    stem = input_path.stem.replace("_gated", "")
    labels_dir = DATA_DIR / "labels"
    human_labels = load_labels(labels_dir / f"human_{stem}.jsonl", HumanLabel)
    judge_labels = load_labels(labels_dir / f"judge_{judge_variant}_{stem}.jsonl", JudgeLabel)
    df = build_analysis_df(traces, human_labels, judge_labels)

    # Diagnose calibration
    result = _diagnose_phase_a(
        analysis_result.agreement_raw,
        judge_variant,
        metrics_path_str,
        json_path=json_path,
    )

    # Print report
    _print_phase_a_report(result, df)

    # Auto-generate decision
    if decision_override is not None:
        decision = decision_override
    elif result.calibrated:
        decision = "Judge calibrated, proceed to Phase B"
    else:
        bad = result.miscalibrated_dims[0] if result.miscalibrated_dims else "unknown"
        short = DIMENSION_SHORT.get(bad, bad)
        decision = f"Miscalibrated on {short} — revise judge prompt"

    # Log iteration
    iter_json_path = LOG_DIR / "iterations.json" if json_path is None else json_path

    iter_num = next_iteration_number(iter_json_path)
    record = IterationRecord(
        iteration=iter_num,
        date=str(date.today()),
        phase="A",
        change=f"Phase A calibration check with {judge_variant}",
        hypothesis="Judge agrees with human >= 80% on all dimensions",
        metrics_path=metrics_path_str,
        agreement_raw=result.agreement_raw,
        decision=decision,
    )
    append_iteration(record, md_path=md_path, json_path=iter_json_path)

    return result


# ---------------------------------------------------------------------------
# Phase B helpers
# ---------------------------------------------------------------------------


def _compute_improvement(baseline_fail: float, corrected_fail: float) -> float:
    """Compute the improvement ratio: (baseline_fail - corrected_fail) / baseline_fail.

    Args:
        baseline_fail: Baseline failure rate (0.0–1.0).
        corrected_fail: Corrected failure rate (0.0–1.0).

    Returns:
        Improvement ratio, or 0.0 if baseline_fail <= 0.
    """
    if baseline_fail <= 0:
        return 0.0
    return (baseline_fail - corrected_fail) / baseline_fail


def _diagnose_phase_b(baseline: AnalysisResult) -> PhaseBResult:
    """Identify the worst-performing segment and dimension in the baseline.

    Ranks segments by average judge pass rate across all dimensions (ascending),
    then finds the worst dimension within that segment.

    Args:
        baseline: AnalysisResult from the baseline run_analysis call.

    Returns:
        PhaseBResult with worst_segment, worst_dimension, and target_met=False.
    """
    baseline_fail_rate = 1.0 - baseline.overall_pass_rate_judge

    if not baseline.segment_metrics:
        return PhaseBResult(
            baseline_variant=baseline.variant,
            baseline_failure_rate=baseline_fail_rate,
            target_met=False,
        )

    # Rank segments by average judge pass rate (ascending = worst first)
    segment_avg: dict[str, float] = {}
    for seg, metrics in baseline.segment_metrics.items():
        judge_rates: dict[str, float] = metrics.get("judge_pass_rates", {})
        if judge_rates:
            segment_avg[seg] = sum(judge_rates.values()) / len(judge_rates)
        else:
            segment_avg[seg] = 0.0

    worst_segment = min(segment_avg, key=lambda s: segment_avg[s])

    # Find worst dimension in that segment
    seg_data = baseline.segment_metrics[worst_segment]
    judge_rates_seg: dict[str, float] = seg_data.get("judge_pass_rates", {})
    if judge_rates_seg:
        worst_dimension = min(judge_rates_seg, key=lambda d: judge_rates_seg[d])
    else:
        worst_dimension = DIMENSION_FIELDS[0]

    return PhaseBResult(
        baseline_variant=baseline.variant,
        baseline_failure_rate=baseline_fail_rate,
        worst_segment=worst_segment,
        worst_dimension=worst_dimension,
        target_met=False,
    )


def _print_phase_b_diagnostic(
    result: PhaseBResult,
    baseline: AnalysisResult,
    failing_items: list[dict[str, Any]] | None = None,
) -> None:
    """Print the Phase B diagnostic report (no corrected data available).

    Args:
        result: PhaseBResult from _diagnose_phase_b.
        baseline: AnalysisResult used to look up segment-level gate + judge rates.
        failing_items: Optional list of failing item examples from get_failing_examples.
    """
    print()
    print("=" * 60)
    print("Phase B — Generator Correction")
    print("=" * 60)
    print("  Note: Phase A calibration complete. Targeting generator weaknesses.")
    print()
    print(f"  Baseline variant:     {result.baseline_variant}")
    print(f"  Baseline failure rate: {result.baseline_failure_rate:.1%}")
    print(f"  Target: >= {BASELINE_FAILURE_FLOOR:.0%} baseline failure rate to justify correction")
    print()

    if result.worst_segment:
        seg = result.worst_segment
        seg_data = baseline.segment_metrics.get(seg, {})
        gate_data = baseline.gate_stats.get(seg, {})
        gate_rate = float(gate_data.get("rate", 0.0))
        judge_rates: dict[str, float] = seg_data.get("judge_pass_rates", {})
        avg_judge = sum(judge_rates.values()) / len(judge_rates) if judge_rates else 0.0

        print(f"  Worst segment: {seg}")
        print(f"    Gate pass rate:  {gate_rate:.1%}")
        print(f"    Judge pass rate: {avg_judge:.1%}")

        if result.worst_dimension:
            short = DIMENSION_SHORT.get(result.worst_dimension, result.worst_dimension)
            dim_rate = judge_rates.get(result.worst_dimension, 0.0)
            print(f"    Worst dimension: {short} ({result.worst_dimension}) — {dim_rate:.1%}")

        print()

    if failing_items:
        print(f"  Failing examples ({len(failing_items)} shown):")
        for ex in failing_items:
            print(f"    [{ex['trace_id']}] {ex['field_name']}: {ex['field_value']}")
        print()

    print("  Action: Revise generator prompt to improve the worst segment/dimension.")
    print()


def _print_phase_b_comparison(
    baseline: AnalysisResult,
    corrected: AnalysisResult,
    improvement: float,
) -> None:
    """Print the Phase B comparison report (baseline vs corrected).

    Prints success criteria with pass/fail marks and warns on any dimension
    in the corrected data that falls below AGREEMENT_THRESHOLD.

    Args:
        baseline: AnalysisResult from the baseline run.
        corrected: AnalysisResult from the corrected run.
        improvement: Pre-computed improvement ratio from _compute_improvement.
    """
    baseline_fail = 1.0 - baseline.overall_pass_rate_judge
    corrected_fail = 1.0 - corrected.overall_pass_rate_judge
    corrected_pass = corrected.overall_pass_rate_judge

    def _mark(condition: bool) -> str:
        return "✓" if condition else "✗"

    floor_met = baseline_fail >= BASELINE_FAILURE_FLOOR
    target_met = improvement >= IMPROVEMENT_TARGET
    overall_met = corrected_pass >= OVERALL_PASS_TARGET

    print()
    print("=" * 60)
    print("Phase B — Generator Correction (Comparison)")
    print("=" * 60)
    print(
        f"  Baseline failure rate:  {baseline_fail:.1%}"
        f"    (target: >= {BASELINE_FAILURE_FLOOR:.0%} {_mark(floor_met)})"
    )
    print(f"  Corrected failure rate:  {corrected_fail:.1%}")
    print(
        f"  Improvement ratio:      {improvement:.1%}"
        f"    (target: >= {IMPROVEMENT_TARGET:.0%} {_mark(target_met)})"
    )
    print(
        f"  Overall pass rate:      {corrected_pass:.1%}"
        f"    (target: >= {OVERALL_PASS_TARGET:.0%} {_mark(overall_met)})"
    )
    print()

    # Warn on any corrected dimension below agreement threshold
    below_threshold = [
        dim
        for dim in DIMENSION_FIELDS
        if corrected.agreement_raw.get(dim, 1.0) < AGREEMENT_THRESHOLD
    ]
    if below_threshold:
        print("  WARNING: Corrected data has dimensions below agreement threshold:")
        for dim in below_threshold:
            short = DIMENSION_SHORT.get(dim, dim)
            rate = corrected.agreement_raw.get(dim, 0.0)
            print(f"    {short} {dim}: {rate:.1%}")
        print()


def run_phase_b(
    baseline_metrics_path: Path,
    corrected_metrics_path: Path | None = None,
    decision_override: str | None = None,
    *,
    json_path: Path | None = None,
    md_path: Path | None = None,
) -> PhaseBResult:
    """Run Phase B: generator correction diagnostic or comparison.

    Diagnostic mode (corrected_metrics_path=None): loads the baseline metrics,
    identifies the worst segment, fetches failing examples, prints diagnostic,
    and logs the iteration.

    Comparison mode (corrected_metrics_path provided): loads both metrics,
    runs run_comparison for charts, computes improvement ratio, prints the
    comparison report, and logs the iteration.

    Args:
        baseline_metrics_path: Path to the baseline step5_*.json metrics file.
        corrected_metrics_path: Path to the corrected step5_*.json (comparison mode).
        decision_override: If provided, overrides the auto-generated decision text.
        json_path: Override for the iterations JSON path (testing hook).
        md_path: Override for the iterations Markdown path (testing hook).

    Returns:
        PhaseBResult with diagnostic or comparison results.
    """
    from sdg.human_labeler import load_and_validate_traces

    iter_json_path = LOG_DIR / "iterations.json" if json_path is None else json_path

    baseline = AnalysisResult.model_validate_json(baseline_metrics_path.read_text())

    # ---- Diagnostic mode ----
    if corrected_metrics_path is None:
        result = _diagnose_phase_b(baseline)

        # Load traces and judge labels for failing examples
        failing_items: list[dict[str, Any]] = []
        if result.worst_segment and result.worst_dimension:
            # Reconstruct gated input path from baseline input_path
            input_path = Path(baseline.input_path)
            if input_path.exists():
                traces = load_and_validate_traces(input_path)
                stem = input_path.stem.replace("_gated", "")
                labels_dir = DATA_DIR / "labels"
                judge_labels = load_labels_jsonl(
                    labels_dir / f"judge_{DEFAULT_JUDGE_VARIANT}_{stem}.jsonl",
                    JudgeLabel,
                )
                failing_items = get_failing_examples(
                    traces,
                    judge_labels,
                    result.worst_segment,
                    result.worst_dimension,
                    limit=5,
                )

        _print_phase_b_diagnostic(result, baseline, failing_items)

        if decision_override is not None:
            decision = decision_override
        else:
            seg = result.worst_segment or "unknown"
            short = DIMENSION_SHORT.get(result.worst_dimension or "", result.worst_dimension or "")
            decision = f"Revise generator for {seg}/{short} to reduce failure rate"

        iter_num = next_iteration_number(iter_json_path)
        record = IterationRecord(
            iteration=iter_num,
            date=str(date.today()),
            phase="B",
            change=f"Phase B diagnostic for {baseline.variant}",
            metrics_path=str(baseline_metrics_path),
            failure_rate=result.baseline_failure_rate,
            decision=decision,
        )
        append_iteration(record, md_path=md_path, json_path=iter_json_path)
        return result

    # ---- Comparison mode ----
    from sdg.analysis import run_comparison

    run_comparison(baseline_metrics_path, corrected_metrics_path)

    corrected = AnalysisResult.model_validate_json(corrected_metrics_path.read_text())
    baseline_fail = 1.0 - baseline.overall_pass_rate_judge
    corrected_fail = 1.0 - corrected.overall_pass_rate_judge
    improvement = _compute_improvement(baseline_fail, corrected_fail)

    overall_met = corrected.overall_pass_rate_judge >= OVERALL_PASS_TARGET
    floor_met = baseline_fail >= BASELINE_FAILURE_FLOOR
    target_met = improvement >= IMPROVEMENT_TARGET and floor_met and overall_met

    result_b = PhaseBResult(
        baseline_variant=baseline.variant,
        baseline_failure_rate=baseline_fail,
        corrected_variant=corrected.variant,
        corrected_failure_rate=corrected_fail,
        improvement_ratio=improvement,
        target_met=target_met,
    )

    _print_phase_b_comparison(baseline, corrected, improvement)

    if decision_override is not None:
        decision = decision_override
    elif target_met:
        decision = "Improvement targets met — generator correction successful"
    else:
        decision = "Improvement targets not met — further iteration required"

    iter_num = next_iteration_number(iter_json_path)
    record = IterationRecord(
        iteration=iter_num,
        date=str(date.today()),
        phase="B",
        change=f"Phase B comparison: {baseline.variant} → {corrected.variant}",
        metrics_path=str(corrected_metrics_path),
        failure_rate=corrected_fail,
        improvement_ratio=improvement,
        decision=decision,
    )
    append_iteration(record, md_path=md_path, json_path=iter_json_path)
    return result_b


# ---------------------------------------------------------------------------
# Internal label loader (avoids circular import with sdg.analysis.load_labels)
# ---------------------------------------------------------------------------


def load_labels_jsonl[T: BaseModel](path: Path, model_class: type[T]) -> list[T]:
    """Load a JSONL file of Pydantic model instances (iteration-internal copy).

    Mirrors sdg.analysis.load_labels to avoid triggering a circular import
    in diagnostic-mode run_phase_b when sdg.analysis is not yet on the call stack.

    Args:
        path: Path to the JSONL file.
        model_class: A Pydantic BaseModel subclass to validate each line.

    Returns:
        List of validated model instances.
    """
    from pydantic import ValidationError

    if not path.exists():
        return []

    results: list[T] = []
    with path.open() as fh:
        for lineno, raw in enumerate(fh, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                results.append(model_class.model_validate_json(raw))
            except (ValidationError, ValueError) as exc:
                print(f"WARNING: Skipping malformed line {lineno} in {path}: {exc}")
    return results


# ---------------------------------------------------------------------------
# Status formatting
# ---------------------------------------------------------------------------


def format_status(json_path: Path) -> str:
    """Return a human-readable summary of the iteration log.

    Args:
        json_path: Path to the iterations.json log file.

    Returns:
        A multi-line string. If the file is absent or empty, returns
        "No iterations logged yet." Otherwise returns one header line
        plus one detail line per entry.
    """
    if not json_path.exists():
        return "No iterations logged yet."

    try:
        text = json_path.read_text().strip()
        if not text:
            return "No iterations logged yet."
        records: list[dict[str, Any]] = json.loads(text)
        if not records:
            return "No iterations logged yet."
    except (json.JSONDecodeError, ValueError):
        return "No iterations logged yet."

    lines: list[str] = [f"Iteration log: {len(records)} entries"]
    for rec in records:
        num = rec.get("iteration", "?")
        phase = rec.get("phase", "?")
        decision = rec.get("decision", "")
        metric_parts: list[str] = []
        if rec.get("failure_rate") is not None:
            metric_parts.append(f"failure_rate={rec['failure_rate']:.3f}")
        if rec.get("improvement_ratio") is not None:
            metric_parts.append(f"improvement_ratio={rec['improvement_ratio']:.3f}")
        metric_str = f" ({', '.join(metric_parts)})" if metric_parts else ""
        lines.append(f"  #{num} [{phase}] {decision}{metric_str}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI argument parser
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    """Build and return the iteration CLI argument parser.

    Returns:
        Configured ArgumentParser with phase-a, phase-b, and status subparsers.
    """
    parser = argparse.ArgumentParser(
        prog="python -m sdg.iteration",
        description="Step 6: Iteration — Phase A (judge calibration)"
        " and Phase B (generator correction).",
    )
    subparsers = parser.add_subparsers(dest="subcommand")

    # --- phase-a subparser ---
    phase_a = subparsers.add_parser(
        "phase-a",
        help="Run Phase A judge calibration check.",
    )
    phase_a.add_argument(
        "--input",
        dest="input_file",
        type=Path,
        default=None,
        help="Path to the gated JSONL file. Auto-discovered if omitted.",
    )
    phase_a.add_argument(
        "--judge-variant",
        default=DEFAULT_JUDGE_VARIANT,
        help=f"Judge prompt variant (default: {DEFAULT_JUDGE_VARIANT}).",
    )
    phase_a.add_argument(
        "--decision",
        default=None,
        help="Override the auto-generated decision text logged in the iteration record.",
    )

    # --- phase-b subparser ---
    phase_b = subparsers.add_parser(
        "phase-b",
        help="Run Phase B generator correction diagnostic or comparison.",
    )
    phase_b.add_argument(
        "--baseline",
        type=Path,
        required=True,
        help="Path to the baseline step5_*.json metrics file.",
    )
    phase_b.add_argument(
        "--corrected",
        type=Path,
        default=None,
        help="Path to the corrected step5_*.json metrics file (enables comparison mode).",
    )
    phase_b.add_argument(
        "--decision",
        default=None,
        help="Override the auto-generated decision text logged in the iteration record.",
    )

    # --- status subparser ---
    subparsers.add_parser(
        "status",
        help="Print a summary of the iteration log.",
    )

    return parser


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """CLI entry point for sdg.iteration.

    Dispatches to format_status, run_phase_a, or run_phase_b based on the
    parsed subcommand.
    """
    parser = _build_parser()
    args = parser.parse_args()

    if args.subcommand is None:
        parser.print_help()
        return

    if args.subcommand == "status":
        print(format_status(LOG_DIR / "iterations.json"))
        return

    # Weave init (shared for phase-a and phase-b)
    from sdg.config import WANDB_API_KEY, WEAVE_PROJECT

    if WANDB_API_KEY:
        try:
            import weave

            weave.init(WEAVE_PROJECT)
        except Exception as exc:  # noqa: BLE001
            print(f"WARNING: Weave init failed: {exc}", file=sys.stderr)

    if args.subcommand == "phase-a":
        # Resolve input path
        from sdg.human_labeler import discover_gated_file

        if args.input_file is not None:
            input_path = args.input_file
            if not input_path.exists():
                print(f"ERROR: Input file not found: {input_path}", file=sys.stderr)
                sys.exit(1)
        else:
            from sdg.config import DATA_DIR

            discovered = discover_gated_file(DATA_DIR / "generated")
            if discovered is None:
                print(
                    "ERROR: Could not auto-discover a gated JSONL file in data/generated/. "
                    "Pass --input explicitly.",
                    file=sys.stderr,
                )
                sys.exit(1)
            input_path = discovered
            print(f"Auto-discovered input: {input_path}")

        run_phase_a(
            input_path,
            judge_variant=args.judge_variant,
            decision_override=args.decision,
        )
        return

    if args.subcommand == "phase-b":
        baseline_path: Path = args.baseline
        corrected_path: Path | None = args.corrected

        if not baseline_path.exists():
            print(f"ERROR: Baseline file not found: {baseline_path}", file=sys.stderr)
            sys.exit(1)
        if corrected_path is not None and not corrected_path.exists():
            print(f"ERROR: Corrected file not found: {corrected_path}", file=sys.stderr)
            sys.exit(1)

        run_phase_b(
            baseline_path,
            corrected_path,
            decision_override=args.decision,
        )
        return


if __name__ == "__main__":
    main()
