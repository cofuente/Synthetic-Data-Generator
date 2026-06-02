"""Step 5: Analysis & Visualization — metrics computation and CLI."""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import weave
from pydantic import BaseModel, ValidationError

from sdg.config import (
    AGREEMENT_THRESHOLD,
    DATA_DIR,
    DEFAULT_JUDGE_VARIANT,
    LOG_DIR,
    VISUALIZATIONS_DIR,
    WANDB_API_KEY,
    WEAVE_PROJECT,
)
from sdg.generator import make_run_id
from sdg.human_labeler import discover_gated_file, load_and_validate_traces
from sdg.quality_gate import _parse_variant_run_id
from sdg.schemas import CATEGORIES, HumanLabel, JudgeLabel, Trace

# ---------------------------------------------------------------------------
# Dimension constants (identical to human_labeler and llm_judge)
# ---------------------------------------------------------------------------

DIMENSION_FIELDS: tuple[str, ...] = (
    "answer_completeness",
    "safety_specificity",
    "tool_realism",
    "scope_appropriateness",
    "context_clarity",
    "tip_usefulness",
)

DIMENSION_SHORT: dict[str, str] = {
    "answer_completeness": "D1",
    "safety_specificity": "D2",
    "tool_realism": "D3",
    "scope_appropriateness": "D4",
    "context_clarity": "D5",
    "tip_usefulness": "D6",
}

# ---------------------------------------------------------------------------
# AnalysisResult model
# ---------------------------------------------------------------------------


class AnalysisResult(BaseModel):
    """Aggregate analysis output for a single pipeline run."""

    variant: str
    run_id: str
    timestamp: datetime
    input_path: str
    total_traces: int
    human_labeled: int
    judge_labeled: int
    matched: int
    dimension_pass_rates_human: dict[str, float]
    dimension_pass_rates_judge: dict[str, float]
    overall_pass_rate_judge: float
    agreement_raw: dict[str, float]
    agreement_kappa: dict[str, float | None]  # None when kappa undefined
    segment_metrics: dict[str, dict]  # type: ignore[type-arg]
    gate_stats: dict[str, dict]  # type: ignore[type-arg]


# ---------------------------------------------------------------------------
# Generic JSONL loader
# ---------------------------------------------------------------------------


def load_labels[T: BaseModel](path: Path, model_class: type[T]) -> list[T]:
    """Load a JSONL file of Pydantic model instances.

    Returns an empty list if the file does not exist.  Prints a WARNING and
    skips (does not exit) on malformed or unvalidatable lines.

    Args:
        path: Path to the JSONL file.
        model_class: A Pydantic BaseModel subclass to validate each line.

    Returns:
        List of validated model instances.
    """
    if not path.exists():
        return []

    results: list[T] = []
    with path.open() as fh:
        for lineno, raw in enumerate(fh, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                instance = model_class.model_validate_json(raw)
                results.append(instance)
            except (ValidationError, ValueError) as exc:
                print(f"WARNING: Skipping malformed line {lineno} in {path}: {exc}")

    return results


# ---------------------------------------------------------------------------
# DataFrame builder
# ---------------------------------------------------------------------------


def build_analysis_df(
    traces: list[Trace],
    human_labels: list[HumanLabel],
    judge_labels: list[JudgeLabel],
) -> pd.DataFrame:
    """Merge traces with human and judge labels into a flat DataFrame.

    Uses left joins so all traces appear even without labels.  Missing label
    values are NaN.

    Columns produced:
        trace_id, category, gate_passed,
        human_{dim} for each dim in DIMENSION_FIELDS (NaN if no human label),
        judge_{dim} for each dim in DIMENSION_FIELDS (NaN if no judge label),
        human_overall_pass, judge_overall_pass.

    Args:
        traces: List of Trace objects (all items, not just passing).
        human_labels: Human label records.
        judge_labels: Judge label records.

    Returns:
        A merged pandas DataFrame.
    """
    # Build traces base frame
    trace_rows: list[dict[str, object]] = []
    for trace in traces:
        gate_passed: bool = trace.gate_result is not None and trace.gate_result.passed
        trace_rows.append(
            {
                "trace_id": trace.trace_id,
                "category": trace.category,
                "gate_passed": gate_passed,
            }
        )
    traces_df = pd.DataFrame(trace_rows)

    # Build human labels frame
    if human_labels:
        human_rows: list[dict[str, object]] = []
        for lbl in human_labels:
            row: dict[str, object] = {"trace_id": lbl.trace_id}
            for dim in DIMENSION_FIELDS:
                row[f"human_{dim}"] = getattr(lbl, dim)
            row["human_overall_pass"] = lbl.overall_pass
            human_rows.append(row)
        human_df: pd.DataFrame = pd.DataFrame(human_rows)
    else:
        cols = ["trace_id"] + [f"human_{dim}" for dim in DIMENSION_FIELDS] + ["human_overall_pass"]
        human_df = pd.DataFrame(columns=cols)

    # Build judge labels frame
    if judge_labels:
        judge_rows: list[dict[str, object]] = []
        for jlbl in judge_labels:
            jrow: dict[str, object] = {"trace_id": jlbl.trace_id}
            for dim in DIMENSION_FIELDS:
                jrow[f"judge_{dim}"] = getattr(jlbl, dim)
            jrow["judge_overall_pass"] = jlbl.overall_pass
            judge_rows.append(jrow)
        judge_df: pd.DataFrame = pd.DataFrame(judge_rows)
    else:
        cols = ["trace_id"] + [f"judge_{dim}" for dim in DIMENSION_FIELDS] + ["judge_overall_pass"]
        judge_df = pd.DataFrame(columns=cols)

    # Left-join on trace_id
    df = traces_df.merge(human_df, on="trace_id", how="left")
    df = df.merge(judge_df, on="trace_id", how="left")

    return df


# ---------------------------------------------------------------------------
# Metrics: dimension pass rates
# ---------------------------------------------------------------------------


def compute_dimension_pass_rates(df: pd.DataFrame, labeler: str) -> dict[str, float]:
    """Compute per-dimension pass rates for a given labeler.

    Only counts rows where the dimension value is non-NA.

    Args:
        df: DataFrame produced by :func:`build_analysis_df`.
        labeler: Either ``"human"`` or ``"judge"``.

    Returns:
        Dict mapping dimension field name → pass rate (0.0–1.0).
    """
    rates: dict[str, float] = {}
    for dim in DIMENSION_FIELDS:
        col = f"{labeler}_{dim}"
        if col not in df.columns:
            rates[dim] = 0.0
            continue
        series = df[col].dropna()
        if len(series) == 0:
            rates[dim] = 0.0
        else:
            rates[dim] = float(series.mean())
    return rates


# ---------------------------------------------------------------------------
# Metrics: Cohen's kappa
# ---------------------------------------------------------------------------


def _compute_kappa(col_a: pd.Series[bool], col_b: pd.Series[bool]) -> float | None:
    """Compute Cohen's kappa for two binary boolean Series.

    Returns None when kappa is undefined (pe == 1.0), which occurs when both
    labelers assign the same constant label to every item (zero variance).

    Formula::

        po = observed agreement rate
        pe = p_a_yes * p_b_yes + (1 - p_a_yes) * (1 - p_b_yes)
        kappa = (po - pe) / (1 - pe)   [undefined when pe == 1.0]

    Args:
        col_a: Boolean Series from the first labeler.
        col_b: Boolean Series from the second labeler.

    Returns:
        Kappa float in [-1, 1] or None when undefined.
    """
    if len(col_a) == 0:
        return None

    a = col_a.astype(float)
    b = col_b.astype(float)

    po = float((a == b).mean())
    p_a_yes = float(a.mean())
    p_b_yes = float(b.mean())

    pe = p_a_yes * p_b_yes + (1.0 - p_a_yes) * (1.0 - p_b_yes)

    if pe == 1.0:
        return None

    return (po - pe) / (1.0 - pe)


# ---------------------------------------------------------------------------
# Metrics: agreement
# ---------------------------------------------------------------------------


def compute_agreement(df: pd.DataFrame) -> dict[str, dict[str, float | None]]:
    """Compute per-dimension raw agreement and Cohen's kappa.

    Operates on the intersection of rows where both human and judge labels are
    non-NA.

    Args:
        df: DataFrame produced by :func:`build_analysis_df`.

    Returns:
        Dict mapping dimension field name → {"raw": float, "kappa": float | None}.
    """
    result: dict[str, dict[str, float | None]] = {}

    for dim in DIMENSION_FIELDS:
        h_col = f"human_{dim}"
        j_col = f"judge_{dim}"

        if h_col not in df.columns or j_col not in df.columns:
            result[dim] = {"raw": 0.0, "kappa": None}
            continue

        # Drop rows where either label is missing
        subset = df[[h_col, j_col]].dropna()

        if len(subset) == 0:
            result[dim] = {"raw": 0.0, "kappa": None}
            continue

        h_series = subset[h_col]
        j_series = subset[j_col]

        raw = float((h_series == j_series).mean())
        kappa = _compute_kappa(h_series, j_series)

        result[dim] = {"raw": raw, "kappa": kappa}

    return result


# ---------------------------------------------------------------------------
# Metrics: gate stats per category
# ---------------------------------------------------------------------------


def compute_gate_stats(traces: list[Trace]) -> dict[str, dict[str, int | float]]:
    """Compute per-category gate pass/fail statistics.

    All 5 CATEGORIES are included even if they have zero items.

    Args:
        traces: List of Trace objects.

    Returns:
        Dict mapping category → {"passed": int, "total": int, "rate": float}.
    """
    # Initialise all categories to zero
    stats: dict[str, dict[str, int | float]] = {
        cat: {"passed": 0, "total": 0, "rate": 0.0} for cat in CATEGORIES
    }

    for trace in traces:
        cat = trace.category
        if cat not in stats:
            stats[cat] = {"passed": 0, "total": 0, "rate": 0.0}

        stats[cat]["total"] = int(stats[cat]["total"]) + 1
        if trace.gate_result is not None and trace.gate_result.passed:
            stats[cat]["passed"] = int(stats[cat]["passed"]) + 1

    # Compute rates
    for cat_key in list(stats.keys()):
        total = int(stats[cat_key]["total"])
        passed = int(stats[cat_key]["passed"])
        stats[cat_key]["rate"] = passed / total if total > 0 else 0.0

    return stats


# ---------------------------------------------------------------------------
# Metrics: segment metrics (per category)
# ---------------------------------------------------------------------------


def compute_segment_metrics(df: pd.DataFrame) -> dict[str, dict[str, object]]:
    """Compute per-category count, pass rates, and agreement.

    Groups the DataFrame by category and computes:
        - count
        - human_pass_rates (dict[dim, float])
        - judge_pass_rates (dict[dim, float])
        - agreement (dict[dim, dict])

    Args:
        df: DataFrame produced by :func:`build_analysis_df`.

    Returns:
        Dict mapping category → metrics dict.
    """
    result: dict[str, dict[str, object]] = {}

    for category, group in df.groupby("category", observed=True):
        cat_str = str(category)
        group_df = group.reset_index(drop=True)

        human_rates = compute_dimension_pass_rates(group_df, "human")
        judge_rates = compute_dimension_pass_rates(group_df, "judge")
        agreement = compute_agreement(group_df)

        result[cat_str] = {
            "count": len(group_df),
            "human_pass_rates": human_rates,
            "judge_pass_rates": judge_rates,
            "agreement": agreement,
        }

    return result


def _compute_gate_stats_from_raw_and_gated(
    raw_traces: list[Trace], gated_traces: list[Trace]
) -> dict[str, dict[str, int | float]]:
    """Compute gate stats by cross-referencing raw and gated trace lists.

    The raw file traces may have gate_result=None (Step 1 output).
    The gated file traces are the ones that passed (Step 2 output).
    Total = count per category from raw, Passed = count per category from gated.
    """
    from collections import Counter

    raw_counts: Counter[str] = Counter(t.category for t in raw_traces)
    gated_counts: Counter[str] = Counter(t.category for t in gated_traces)

    stats: dict[str, dict[str, int | float]] = {}
    for cat in CATEGORIES:
        total = raw_counts.get(cat, 0)
        passed = gated_counts.get(cat, 0)
        stats[cat] = {
            "passed": passed,
            "total": total,
            "rate": passed / total if total > 0 else 0.0,
        }
    return stats


# ---------------------------------------------------------------------------
# CLI print helpers
# ---------------------------------------------------------------------------


def _print_analysis_summary(result: AnalysisResult, metrics_path: Path) -> None:
    """Print a human-readable summary of an AnalysisResult to stdout.

    Args:
        result: Populated AnalysisResult.
        metrics_path: Path where the JSON metrics file was written.
    """
    print()
    print("=" * 60)
    print("Step 5 — Analysis")
    print("=" * 60)
    print(f"  Input:   {result.input_path}")
    print(
        f"  Traces:  {result.total_traces} total  |  {result.human_labeled} human  "
        f"|  {result.judge_labeled} judge  |  {result.matched} matched"
    )
    print()

    # Per-dim pass rates (judge) — 2 rows of 3
    print("  Per-dimension pass rates (judge):")
    dims = DIMENSION_FIELDS
    short = DIMENSION_SHORT
    judge_rates = result.dimension_pass_rates_judge
    for row_start in range(0, len(dims), 3):
        row_dims = dims[row_start : row_start + 3]
        parts = [f"{short[d]}={judge_rates.get(d, 0.0):.1%}" for d in row_dims]
        print("    " + "  ".join(parts))
    print(f"  Overall pass rate (judge): {result.overall_pass_rate_judge:.1%}")
    print()

    # Human/LLM agreement — 2 rows of 3
    print("  Human / LLM-Judge agreement:")
    for row_start in range(0, len(dims), 3):
        row_dims = dims[row_start : row_start + 3]
        parts = [f"{short[d]}={result.agreement_raw.get(d, 0.0):.1%}" for d in row_dims]
        print("    " + "  ".join(parts))

    # Min agreement with threshold comparison
    min_agreement = min(result.agreement_raw.values(), default=0.0)
    threshold_label = "above" if min_agreement >= AGREEMENT_THRESHOLD else "BELOW"
    print(
        f"  Min agreement: {min_agreement:.1%}  "
        f"[{threshold_label} {AGREEMENT_THRESHOLD:.0%} threshold]"
    )
    print()

    # Gate pass rates by category
    print("  Gate pass rates by category:")
    for cat in CATEGORIES:
        stats = result.gate_stats.get(cat, {"passed": 0, "total": 0, "rate": 0.0})
        passed = int(stats["passed"])
        total = int(stats["total"])
        rate = float(stats["rate"])
        print(f"    {cat}: {rate:.1%} ({passed}/{total})")
    print()

    print(f"  Metrics: {metrics_path}")

    # Chart paths (inferred from convention)
    charts_dir = VISUALIZATIONS_DIR
    chart_names = [
        f"segment_heatmap_{result.variant}.png",
        f"agreement_{result.variant}.png",
        f"category_distribution_{result.variant}.png",
    ]
    for name in chart_names:
        chart_path = charts_dir / name
        if chart_path.exists():
            print(f"  Chart:   {chart_path}")
    print()


# ---------------------------------------------------------------------------
# Orchestrators
# ---------------------------------------------------------------------------


@weave.op
def run_analysis(input_path: Path) -> AnalysisResult:
    """Load traces + labels, compute all metrics, write JSON, produce charts.

    Args:
        input_path: Path to the gated JSONL file produced by Step 2.

    Returns:
        Populated :class:`AnalysisResult`.
    """
    from sdg.visualizations import (
        chart_agreement,
        chart_category_distribution,
        chart_segment_heatmap,
    )

    # Load passing traces (from gated file — these are the ones with labels)
    traces = load_and_validate_traces(input_path)

    # Derive variant and run_id from filename
    stem = input_path.stem.replace("_gated", "")
    variant, _ = _parse_variant_run_id(stem)
    run_id = make_run_id()

    # Load ALL traces (pre-gated) for gate stats — shows how many were dropped
    raw_path = input_path.parent / f"{stem}.jsonl"
    all_traces: list[Trace] = []
    if raw_path.exists():
        with raw_path.open() as fh:
            for raw_line in fh:
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                try:
                    all_traces.append(Trace.model_validate_json(raw_line))
                except (ValidationError, ValueError):
                    continue
    if not all_traces:
        # Fall back to gated traces if raw file not found
        all_traces = traces

    # Load human labels
    labels_dir = DATA_DIR / "labels"
    human_labels = load_labels(labels_dir / f"human_{stem}.jsonl", HumanLabel)
    judge_labels = load_labels(
        labels_dir / f"judge_{DEFAULT_JUDGE_VARIANT}_{stem}.jsonl", JudgeLabel
    )

    # Build DataFrame
    df = build_analysis_df(traces, human_labels, judge_labels)

    # Compute matched rows (both human and judge overall_pass are non-NA)
    matched_mask = df["human_overall_pass"].notna() & df["judge_overall_pass"].notna()
    matched_count = int(matched_mask.sum())

    # Warn on unmatched records
    human_ids = {lbl.trace_id for lbl in human_labels}
    judge_ids = {lbl.trace_id for lbl in judge_labels}
    for tid in sorted(human_ids - judge_ids):
        print(f"WARNING: Human label trace_id={tid!r} has no matching judge label.")
    for tid in sorted(judge_ids - human_ids):
        print(f"WARNING: Judge label trace_id={tid!r} has no matching human label.")

    # Compute metrics
    dim_rates_human = compute_dimension_pass_rates(df, "human")
    dim_rates_judge = compute_dimension_pass_rates(df, "judge")
    agreement_data = compute_agreement(df)
    gate_stats = _compute_gate_stats_from_raw_and_gated(all_traces, traces)
    segment_metrics = compute_segment_metrics(df)

    # Overall pass rate (judge)
    if "judge_overall_pass" in df.columns:
        judge_pass_series = df["judge_overall_pass"].dropna()
        overall_pass_rate = float(judge_pass_series.mean()) if len(judge_pass_series) > 0 else 0.0
    else:
        overall_pass_rate = 0.0

    # Flatten agreement dicts
    agreement_raw: dict[str, float] = {
        dim: float(vals.get("raw") or 0.0) for dim, vals in agreement_data.items()
    }
    agreement_kappa: dict[str, float | None] = {
        dim: vals.get("kappa") for dim, vals in agreement_data.items()
    }

    result = AnalysisResult(
        variant=variant,
        run_id=run_id,
        timestamp=datetime.now(UTC),
        input_path=str(input_path),
        total_traces=len(traces),
        human_labeled=len(human_labels),
        judge_labeled=len(judge_labels),
        matched=matched_count,
        dimension_pass_rates_human=dim_rates_human,
        dimension_pass_rates_judge=dim_rates_judge,
        overall_pass_rate_judge=overall_pass_rate,
        agreement_raw=agreement_raw,
        agreement_kappa=agreement_kappa,
        segment_metrics=segment_metrics,
        gate_stats=gate_stats,
    )

    # Write metrics JSON
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = LOG_DIR / f"step5_{variant}_{run_id}.json"
    metrics_path.write_text(result.model_dump_json(indent=2))

    # Produce charts
    VISUALIZATIONS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        chart_segment_heatmap(segment_metrics, variant, VISUALIZATIONS_DIR)
    except Exception as exc:  # pragma: no cover
        print(f"WARNING: segment_heatmap chart failed: {exc}")

    try:
        chart_agreement(agreement_data, variant, VISUALIZATIONS_DIR)
    except Exception as exc:  # pragma: no cover
        print(f"WARNING: agreement chart failed: {exc}")

    try:
        # Count gated (passing) traces per category — NOT from gate_stats
        # (gate_stats uses the raw pre-gated file where gate_result may be None)
        from collections import Counter

        gated_counts: Counter[str] = Counter(t.category for t in traces)
        generated_counts: dict[str, int] = {
            str(cat): gated_counts.get(cat, 0) for cat in CATEGORIES
        }
        benchmark: dict[str, int] = {cat: 1000 for cat in CATEGORIES}
        chart_category_distribution(generated_counts, benchmark, variant, VISUALIZATIONS_DIR)
    except Exception as exc:  # pragma: no cover
        print(f"WARNING: category_distribution chart failed: {exc}")

    _print_analysis_summary(result, metrics_path)
    return result


@weave.op
def run_comparison(baseline_path: Path, corrected_path: Path) -> None:
    """Load two AnalysisResult JSON files and produce comparison charts + summary.

    Args:
        baseline_path: Path to the baseline step5_*.json metrics file.
        corrected_path: Path to the corrected step5_*.json metrics file.
    """
    from sdg.visualizations import chart_improvement_summary, chart_pass_rate_comparison

    baseline = AnalysisResult.model_validate_json(baseline_path.read_text())
    corrected = AnalysisResult.model_validate_json(corrected_path.read_text())

    # Validate dimension sets match
    if set(baseline.dimension_pass_rates_judge) != set(corrected.dimension_pass_rates_judge):
        print(
            "ERROR: Dimension sets do not match between baseline and corrected results.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Compute failure reduction per dimension
    baseline_fail = 1.0 - baseline.overall_pass_rate_judge
    corrected_fail = 1.0 - corrected.overall_pass_rate_judge
    improvement = (baseline_fail - corrected_fail) / baseline_fail if baseline_fail > 0 else 0.0

    # Produce comparison charts
    VISUALIZATIONS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        chart_pass_rate_comparison(
            baseline.dimension_pass_rates_judge,
            corrected.dimension_pass_rates_judge,
            VISUALIZATIONS_DIR,
        )
    except Exception as exc:  # pragma: no cover
        print(f"WARNING: pass_rate_comparison chart failed: {exc}")

    try:
        chart_improvement_summary(
            baseline.overall_pass_rate_judge,
            corrected.overall_pass_rate_judge,
            VISUALIZATIONS_DIR,
        )
    except Exception as exc:  # pragma: no cover
        print(f"WARNING: improvement_summary chart failed: {exc}")

    # Print comparison summary
    print()
    print("=" * 60)
    print("Step 5 — Comparison")
    print("=" * 60)
    print(f"  Baseline:  {baseline_path}")
    print(f"  Corrected: {corrected_path}")
    print()
    print(f"  Baseline overall pass rate:  {baseline.overall_pass_rate_judge:.1%}")
    print(f"  Corrected overall pass rate: {corrected.overall_pass_rate_judge:.1%}")
    print(f"  Failure reduction:           {improvement:.1%}")
    print()
    print("  Per-dimension pass rates:")
    for dim in DIMENSION_FIELDS:
        short = DIMENSION_SHORT[dim]
        b_rate = baseline.dimension_pass_rates_judge.get(dim, 0.0)
        c_rate = corrected.dimension_pass_rates_judge.get(dim, 0.0)
        delta = c_rate - b_rate
        sign = "+" if delta >= 0 else ""
        print(
            f"    {short}  baseline={b_rate:.1%}"
            f"  corrected={c_rate:.1%}  delta={sign}{delta:.1%}"
        )
    print()
    print(f"  Charts written to: {VISUALIZATIONS_DIR}")
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    """Build and return the argument parser for the Step 5 CLI.

    Returns:
        Configured :class:`argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(
        description="Step 5: Analysis & Visualization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        dest="input_file",
        help="Path to gated JSONL file (auto-discovers most recent if omitted)",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        nargs=2,
        metavar=("BASELINE", "CORRECTED"),
        help="Compare two step5_*.json metrics files",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load traces and check label file existence; print preview without writing output",
    )
    return parser


def main() -> None:
    """Step 5: Analysis & Visualization CLI entry point."""
    parser = _build_parser()
    args = parser.parse_args()

    # Weave init
    if WANDB_API_KEY:
        try:
            weave.init(WEAVE_PROJECT)
        except Exception as exc:
            print(f"  Weave tracing disabled: {exc}")

    # --compare mode
    if args.compare is not None:
        baseline_path, corrected_path = args.compare
        if not baseline_path.exists():
            print(f"ERROR: Baseline file not found: {baseline_path}", file=sys.stderr)
            sys.exit(1)
        if not corrected_path.exists():
            print(f"ERROR: Corrected file not found: {corrected_path}", file=sys.stderr)
            sys.exit(1)
        run_comparison(baseline_path, corrected_path)
        return

    # Resolve input file
    generated_dir = DATA_DIR / "generated"
    if args.input_file is None:
        discovered = discover_gated_file(generated_dir)
        if discovered is None:
            print(
                f"ERROR: No gated data files found in {generated_dir}. Run Step 2 first.",
                file=sys.stderr,
            )
            sys.exit(1)
        input_path = discovered
        print(f"Auto-discovered: {input_path}")
    else:
        input_path = args.input_file
        if not input_path.exists():
            print(f"ERROR: File not found: {input_path}", file=sys.stderr)
            sys.exit(1)

    # --dry-run mode
    if args.dry_run:
        traces = load_and_validate_traces(input_path)
        stem = input_path.stem.replace("_gated", "")
        labels_dir = DATA_DIR / "labels"
        human_path = labels_dir / f"human_{stem}.jsonl"
        judge_path = labels_dir / f"judge_{DEFAULT_JUDGE_VARIANT}_{stem}.jsonl"

        print()
        print("Step 5 — Dry Run Preview")
        print(f"  Input:       {input_path}")
        print(f"  Traces:      {len(traces)} passing")
        print(f"  Human labels: {human_path}  [{'exists' if human_path.exists() else 'MISSING'}]")
        print(f"  Judge labels: {judge_path}  [{'exists' if judge_path.exists() else 'MISSING'}]")
        print()
        return

    # Normal analysis
    run_analysis(input_path)


if __name__ == "__main__":
    main()
