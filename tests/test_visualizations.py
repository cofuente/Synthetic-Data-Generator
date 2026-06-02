"""Tests for sdg.visualizations — Step 5 chart rendering."""

from __future__ import annotations

from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Shared test fixtures
# ---------------------------------------------------------------------------

DIMS = (
    "answer_completeness",
    "safety_specificity",
    "tool_realism",
    "scope_appropriateness",
    "context_clarity",
    "tip_usefulness",
)


@pytest.fixture
def sample_segment_metrics() -> dict:  # type: ignore[type-arg]
    return {
        "plumbing_repair": {
            "count": 5,
            "human_pass_rates": {d: 1.0 for d in DIMS},
            "judge_pass_rates": {d: 0.8 if d == "safety_specificity" else 1.0 for d in DIMS},
            "agreement": {d: {"raw": 0.8, "kappa": 0.5} for d in DIMS},
        },
        "hvac_maintenance": {
            "count": 5,
            "human_pass_rates": {d: 0.9 for d in DIMS},
            "judge_pass_rates": {d: 0.7 if d == "tip_usefulness" else 0.9 for d in DIMS},
            "agreement": {d: {"raw": 0.9, "kappa": 0.6} for d in DIMS},
        },
    }


@pytest.fixture
def sample_agreement() -> dict:  # type: ignore[type-arg]
    return {d: {"raw": 0.85, "kappa": 0.4} for d in DIMS}


# ---------------------------------------------------------------------------
# TestChartSegmentHeatmap
# ---------------------------------------------------------------------------


class TestChartSegmentHeatmap:
    def test_creates_png(self, tmp_path: Path, sample_segment_metrics: dict) -> None:  # type: ignore[type-arg]
        from sdg.visualizations import chart_segment_heatmap

        fig = chart_segment_heatmap(sample_segment_metrics, "baseline_v0", tmp_path)
        out = tmp_path / "segment_heatmap_baseline_v0.png"

        assert fig is not None
        assert out.exists()
        assert out.stat().st_size > 0

    def test_has_two_subplots(self, tmp_path: Path, sample_segment_metrics: dict) -> None:  # type: ignore[type-arg]
        from sdg.visualizations import chart_segment_heatmap

        fig = chart_segment_heatmap(sample_segment_metrics, "baseline_v0", tmp_path)
        assert len(fig.axes) >= 2


# ---------------------------------------------------------------------------
# TestChartAgreement
# ---------------------------------------------------------------------------


class TestChartAgreement:
    def test_creates_png(self, tmp_path: Path, sample_agreement: dict) -> None:  # type: ignore[type-arg]
        from sdg.visualizations import chart_agreement

        fig = chart_agreement(sample_agreement, "baseline_v0", tmp_path)
        out = tmp_path / "agreement_baseline_v0.png"

        assert fig is not None
        assert out.exists()
        assert out.stat().st_size > 0

    def test_has_threshold_line(self, tmp_path: Path, sample_agreement: dict) -> None:  # type: ignore[type-arg]
        from sdg.visualizations import chart_agreement

        fig = chart_agreement(sample_agreement, "baseline_v0", tmp_path)
        ax = fig.axes[0]
        # Threshold is drawn as an axhline — appears as a Line2D in ax.lines
        assert len(ax.lines) >= 1


# ---------------------------------------------------------------------------
# TestChartCategoryDistribution
# ---------------------------------------------------------------------------


class TestChartCategoryDistribution:
    def test_creates_png(self, tmp_path: Path) -> None:
        from sdg.visualizations import chart_category_distribution

        generated = {"plumbing_repair": 12, "hvac_maintenance": 10, "electrical_repair": 11}
        benchmark = {"plumbing_repair": 15, "hvac_maintenance": 12, "electrical_repair": 13}

        fig = chart_category_distribution(generated, benchmark, "baseline_v0", tmp_path)
        out = tmp_path / "category_distribution_baseline_v0.png"

        assert fig is not None
        assert out.exists()
        assert out.stat().st_size > 0


# ---------------------------------------------------------------------------
# TestChartAgreementComparison
# ---------------------------------------------------------------------------


class TestChartAgreementComparison:
    def test_creates_png(self, tmp_path: Path) -> None:
        from sdg.visualizations import chart_agreement_comparison

        before: dict[str, dict[str, float | None]] = {d: {"raw": 0.70, "kappa": 0.3} for d in DIMS}
        after: dict[str, dict[str, float | None]] = {d: {"raw": 0.90, "kappa": 0.6} for d in DIMS}

        fig = chart_agreement_comparison(before, after, tmp_path)
        out = tmp_path / "agreement_comparison.png"

        assert fig is not None
        assert out.exists()
        assert out.stat().st_size > 0

    def test_has_threshold_line(self, tmp_path: Path) -> None:
        from sdg.visualizations import chart_agreement_comparison

        before = {d: {"raw": 0.70, "kappa": None} for d in DIMS}
        after = {d: {"raw": 0.90, "kappa": None} for d in DIMS}

        fig = chart_agreement_comparison(before, after, tmp_path)
        ax = fig.axes[0]
        assert len(ax.lines) >= 1

    def test_has_paired_bars(self, tmp_path: Path) -> None:
        from sdg.visualizations import chart_agreement_comparison

        before = {d: {"raw": 0.70, "kappa": None} for d in DIMS}
        after = {d: {"raw": 0.90, "kappa": None} for d in DIMS}

        fig = chart_agreement_comparison(before, after, tmp_path)
        ax = fig.axes[0]
        # 6 dims × 2 bars = 12 patches (rectangles)
        assert len(ax.patches) >= 12


# ---------------------------------------------------------------------------
# TestChartPassRateComparison
# ---------------------------------------------------------------------------


class TestChartPassRateComparison:
    def test_creates_png(self, tmp_path: Path) -> None:
        from sdg.visualizations import chart_pass_rate_comparison

        baseline = {d: 0.75 for d in DIMS}
        corrected = {d: 0.90 for d in DIMS}

        fig = chart_pass_rate_comparison(baseline, corrected, tmp_path)
        out = tmp_path / "pass_rate_comparison.png"

        assert fig is not None
        assert out.exists()
        assert out.stat().st_size > 0


# ---------------------------------------------------------------------------
# TestChartImprovementSummary
# ---------------------------------------------------------------------------


class TestChartImprovementSummary:
    def test_creates_png(self, tmp_path: Path) -> None:
        from sdg.visualizations import chart_improvement_summary

        fig = chart_improvement_summary(0.65, 0.85, tmp_path)
        out = tmp_path / "improvement_summary.png"

        assert fig is not None
        assert out.exists()
        assert out.stat().st_size > 0

    def test_annotates_improvement(self, tmp_path: Path) -> None:
        from sdg.visualizations import chart_improvement_summary

        fig = chart_improvement_summary(0.60, 0.80, tmp_path)
        ax = fig.axes[0]

        # Find text annotations that contain "%"
        pct_texts = [t.get_text() for t in ax.texts if "%" in t.get_text()]
        assert len(pct_texts) >= 1
