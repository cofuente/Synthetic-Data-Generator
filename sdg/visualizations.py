"""Step 5: Chart rendering for analysis and comparison results."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.figure

matplotlib.use("Agg")  # non-interactive backend — MUST be before pyplot import
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from sdg.config import (
    AGREEMENT_THRESHOLD,
    CHART_DPI,
    CHART_FIGSIZE,
    CHART_HEATMAP_CMAP,
    DISTRIBUTION_FLOOR,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DIMENSION_FIELDS: tuple[str, ...] = (
    "answer_completeness",
    "safety_specificity",
    "tool_realism",
    "scope_appropriateness",
    "context_clarity",
    "tip_usefulness",
)

DIM_SHORT_LABELS: list[str] = ["D1", "D2", "D3", "D4", "D5", "D6"]


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _save_and_close(fig: matplotlib.figure.Figure, path: Path) -> None:
    """Save figure to PNG and close it to free memory."""
    plt.tight_layout()
    fig.savefig(path, dpi=CHART_DPI, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Task 4 — Single-run chart functions
# ---------------------------------------------------------------------------


def chart_segment_heatmap(
    segment_metrics: dict[str, dict],  # type: ignore[type-arg]
    variant: str,
    output_dir: Path,
) -> matplotlib.figure.Figure:
    """Dual-panel heatmap: human pass rates (left) and judge pass rates (right).

    Rows = categories, columns = 6 quality dimensions.

    Args:
        segment_metrics: Output of ``compute_segment_metrics``.
            Keys are category strings; each value contains ``human_pass_rates``
            and ``judge_pass_rates`` sub-dicts (dim -> 0.0-1.0).
        variant: Prompt variant label used in title and filename.
        output_dir: Directory where the PNG will be saved.

    Returns:
        The :class:`matplotlib.figure.Figure` object (already closed).
    """
    categories = sorted(segment_metrics.keys())
    cat_labels = [c.replace("_", " ").title() for c in categories]

    # Build 2-D arrays: rows = categories, cols = dimensions (scaled to %)
    human_matrix = np.array(
        [
            [
                segment_metrics[cat]["human_pass_rates"].get(dim, 0.0) * 100
                for dim in DIMENSION_FIELDS
            ]
            for cat in categories
        ],
        dtype=float,
    )
    judge_matrix = np.array(
        [
            [
                segment_metrics[cat]["judge_pass_rates"].get(dim, 0.0) * 100
                for dim in DIMENSION_FIELDS
            ]
            for cat in categories
        ],
        dtype=float,
    )

    fig, (ax_human, ax_judge) = plt.subplots(1, 2, figsize=(CHART_FIGSIZE[0] + 4, CHART_FIGSIZE[1]))

    heatmap_kwargs: dict[str, object] = {
        "cmap": CHART_HEATMAP_CMAP,
        "annot": True,
        "fmt": ".0f",
        "vmin": 0,
        "vmax": 100,
        "xticklabels": DIM_SHORT_LABELS,
        "yticklabels": cat_labels,
    }

    sns.heatmap(human_matrix, ax=ax_human, **heatmap_kwargs)
    ax_human.set_title("Human Pass Rate (%)")

    sns.heatmap(judge_matrix, ax=ax_judge, **heatmap_kwargs)
    ax_judge.set_title("Judge Pass Rate (%)")

    fig.suptitle(f"Segment Heatmap — {variant}")

    out = output_dir / f"segment_heatmap_{variant}.png"
    _save_and_close(fig, out)
    return fig


def chart_agreement(
    agreement_raw: dict[str, dict[str, float | None]],
    variant: str,
    output_dir: Path,
) -> matplotlib.figure.Figure:
    """Bar chart of per-dimension human-vs-judge raw agreement with threshold line.

    Args:
        agreement_raw: ``{dim: {"raw": float, "kappa": float | None}}``.
        variant: Prompt variant label used in title and filename.
        output_dir: Directory where the PNG will be saved.

    Returns:
        The :class:`matplotlib.figure.Figure` object (already closed).
    """
    values = [(agreement_raw.get(dim, {}).get("raw") or 0.0) * 100 for dim in DIMENSION_FIELDS]
    x = np.arange(len(DIM_SHORT_LABELS))

    fig, ax = plt.subplots(figsize=CHART_FIGSIZE)
    bars = ax.bar(x, values, color="steelblue")

    # Threshold line
    threshold_pct = AGREEMENT_THRESHOLD * 100
    ax.axhline(
        threshold_pct,
        color="red",
        linestyle="--",
        label=f"Threshold ({threshold_pct:.0f}%)",
    )

    # Annotate each bar
    for bar, val in zip(bars, values, strict=False):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.5,
            f"{val:.0f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(DIM_SHORT_LABELS)
    ax.set_ylabel("Agreement (%)")
    ax.set_ylim(0, 110)
    ax.set_title(f"Human vs. LLM-Judge Agreement — {variant}")
    ax.legend()

    out = output_dir / f"agreement_{variant}.png"
    _save_and_close(fig, out)
    return fig


def chart_category_distribution(
    generated_counts: dict[str, int],
    benchmark_counts: dict[str, int],
    variant: str,
    output_dir: Path,
) -> matplotlib.figure.Figure:
    """Side-by-side bar chart of generated vs benchmark category proportions.

    Args:
        generated_counts: ``{category: int}`` raw counts from the pipeline run.
        benchmark_counts: ``{category: int}`` raw counts from the benchmark set.
        variant: Prompt variant label used in title and filename.
        output_dir: Directory where the PNG will be saved.

    Returns:
        The :class:`matplotlib.figure.Figure` object (already closed).
    """
    categories = sorted(set(generated_counts) | set(benchmark_counts))
    cat_labels = [c.replace("_", " ").title() for c in categories]

    gen_total = sum(generated_counts.values()) or 1
    bench_total = sum(benchmark_counts.values()) or 1

    gen_pct = [generated_counts.get(c, 0) / gen_total * 100 for c in categories]
    bench_pct = [benchmark_counts.get(c, 0) / bench_total * 100 for c in categories]

    x = np.arange(len(categories))
    width = 0.35

    fig, ax = plt.subplots(figsize=CHART_FIGSIZE)
    gen_bars = ax.bar(x - width / 2, gen_pct, width, label="Generated", color="steelblue")
    ax.bar(x + width / 2, bench_pct, width, label="Benchmark", color="darkorange")

    # Floor line
    ax.axhline(
        DISTRIBUTION_FLOOR * 100,
        color="red",
        linestyle="--",
        label=f"Floor ({DISTRIBUTION_FLOOR * 100:.0f}%)",
    )

    # Annotate generated bars with raw counts
    for bar, cat in zip(gen_bars, categories, strict=False):
        count = generated_counts.get(cat, 0)
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.5,
            str(count),
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(cat_labels, rotation=15, ha="right")
    ax.set_ylabel("Proportion (%)")
    ax.set_title(f"Category Distribution vs. Benchmark — {variant}")
    ax.legend()

    out = output_dir / f"category_distribution_{variant}.png"
    _save_and_close(fig, out)
    return fig


# ---------------------------------------------------------------------------
# Task 5 — Comparison chart functions
# ---------------------------------------------------------------------------


def chart_agreement_comparison(
    before: dict[str, dict[str, float | None]],
    after: dict[str, dict[str, float | None]],
    output_dir: Path,
) -> matplotlib.figure.Figure:
    """Paired bar chart of per-dimension agreement: before vs after Phase A.

    Args:
        before: Pre-calibration agreement data (``{dim: {"raw": float, ...}}``).
        after: Post-calibration agreement data (same shape).
        output_dir: Directory where the PNG will be saved.

    Returns:
        The :class:`matplotlib.figure.Figure` object (already closed).
    """
    before_vals = [(before.get(dim, {}).get("raw") or 0.0) * 100 for dim in DIMENSION_FIELDS]
    after_vals = [(after.get(dim, {}).get("raw") or 0.0) * 100 for dim in DIMENSION_FIELDS]

    x = np.arange(len(DIM_SHORT_LABELS))
    width = 0.35

    fig, ax = plt.subplots(figsize=CHART_FIGSIZE)
    ax.bar(x - width / 2, before_vals, width, label="Before (Phase A)", color="steelblue")
    ax.bar(x + width / 2, after_vals, width, label="After (Phase A)", color="seagreen")

    # Threshold line
    threshold_pct = AGREEMENT_THRESHOLD * 100
    ax.axhline(
        threshold_pct,
        color="red",
        linestyle="--",
        label=f"Threshold ({threshold_pct:.0f}%)",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(DIM_SHORT_LABELS)
    ax.set_ylabel("Agreement (%)")
    ax.set_ylim(0, 110)
    ax.set_title("Human vs. LLM-Judge Agreement — Before & After Phase A")
    ax.legend()

    out = output_dir / "agreement_comparison.png"
    _save_and_close(fig, out)
    return fig


def chart_pass_rate_comparison(
    baseline_rates: dict[str, float],
    corrected_rates: dict[str, float],
    output_dir: Path,
) -> matplotlib.figure.Figure:
    """Paired bar chart of per-dimension pass rates: baseline vs corrected.

    Args:
        baseline_rates: ``{dim: float}`` pass rates (0.0-1.0) for baseline run.
        corrected_rates: ``{dim: float}`` pass rates (0.0-1.0) for corrected run.
        output_dir: Directory where the PNG will be saved.

    Returns:
        The :class:`matplotlib.figure.Figure` object (already closed).
    """
    baseline_vals = [baseline_rates.get(dim, 0.0) * 100 for dim in DIMENSION_FIELDS]
    corrected_vals = [corrected_rates.get(dim, 0.0) * 100 for dim in DIMENSION_FIELDS]

    x = np.arange(len(DIM_SHORT_LABELS))
    width = 0.35

    fig, ax = plt.subplots(figsize=CHART_FIGSIZE)
    ax.bar(x - width / 2, baseline_vals, width, label="Baseline", color="steelblue")
    ax.bar(x + width / 2, corrected_vals, width, label="Corrected", color="seagreen")

    ax.set_xticks(x)
    ax.set_xticklabels(DIM_SHORT_LABELS)
    ax.set_ylabel("Pass Rate (%)")
    ax.set_ylim(0, 110)
    ax.set_title("Per-Dimension Pass Rate — Before vs. After")
    ax.legend()

    out = output_dir / "pass_rate_comparison.png"
    _save_and_close(fig, out)
    return fig


def chart_improvement_summary(
    baseline_overall: float,
    corrected_overall: float,
    output_dir: Path,
) -> matplotlib.figure.Figure:
    """Stacked pass/fail bars for baseline vs corrected with failure-reduction annotation.

    Args:
        baseline_overall: Overall pass rate (0.0-1.0) for baseline run.
        corrected_overall: Overall pass rate (0.0-1.0) for corrected run.
        output_dir: Directory where the PNG will be saved.

    Returns:
        The :class:`matplotlib.figure.Figure` object (already closed).
    """
    baseline_pass = baseline_overall * 100
    corrected_pass = corrected_overall * 100
    baseline_fail = (1.0 - baseline_overall) * 100
    corrected_fail = (1.0 - corrected_overall) * 100

    x = np.array([0, 1])
    width = 0.5
    labels = ["Baseline", "Corrected"]

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.bar(x, [baseline_pass, corrected_pass], width, label="Pass", color="seagreen")
    ax.bar(
        x,
        [baseline_fail, corrected_fail],
        width,
        bottom=[baseline_pass, corrected_pass],
        label="Fail",
        color="tomato",
    )

    # Annotate with failure-reduction percentage
    if baseline_fail > 0:
        reduction = (baseline_fail - corrected_fail) / baseline_fail * 100
        ax.text(
            0.5,
            105,
            f"Failure reduction: {reduction:.0f}%",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, 115)
    ax.set_title("Overall Improvement — Baseline vs. Corrected")
    ax.legend()

    out = output_dir / "improvement_summary.png"
    _save_and_close(fig, out)
    return fig
