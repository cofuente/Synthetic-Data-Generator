"""Step 2: Data quality gate — per-item checks, dedup, distribution, report.

Usage:
    python -m sdg.quality_gate                              # auto-discover input
    python -m sdg.quality_gate --input data/generated/x.jsonl
    python -m sdg.quality_gate --dry-run                    # no output files
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import weave
from pydantic import ValidationError

from sdg.config import DATA_DIR, DISTRIBUTION_FLOOR, LOG_DIR, WANDB_API_KEY, WEAVE_PROJECT
from sdg.schemas import CATEGORIES, GateReport, GateResult, QAItem, Trace

# ---------------------------------------------------------------------------
# Check result and base class
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CheckResult:
    """Result of a single per-item quality check."""

    name: str  # e.g. "D2:safety_info_too_short"
    passed: bool
    detail: str  # e.g. "47 chars < 80 min" or "" if passed


class BaseCheck:
    """Base class for per-item quality checks.

    Subclasses must set ``name`` and ``dimension`` as class attributes
    and implement ``__call__`` with ``@weave.op``.
    """

    name: str
    dimension: str

    def __call__(self, item: QAItem) -> CheckResult:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Concrete checks (6 total)
# ---------------------------------------------------------------------------


class AnswerLengthCheck(BaseCheck):
    """D1: Answer must be at least min_chars characters."""

    name = "D1:answer_too_short"
    dimension = "D1"
    min_chars = 200

    @weave.op
    def __call__(self, item: QAItem) -> CheckResult:
        length = len(item.answer)
        if length < self.min_chars:
            return CheckResult(
                name=self.name,
                passed=False,
                detail=f"{length} chars < {self.min_chars} min",
            )
        return CheckResult(name=self.name, passed=True, detail="")


class SafetyLengthCheck(BaseCheck):
    """D2: safety_info must be at least min_chars characters."""

    name = "D2:safety_info_too_short"
    dimension = "D2"
    min_chars = 80

    @weave.op
    def __call__(self, item: QAItem) -> CheckResult:
        length = len(item.safety_info)
        if length < self.min_chars:
            return CheckResult(
                name=self.name,
                passed=False,
                detail=f"{length} chars < {self.min_chars} min",
            )
        return CheckResult(name=self.name, passed=True, detail="")


class GenericSafetyPhraseCheck(BaseCheck):
    """D2: safety_info must not contain generic phrases."""

    name = "D2:generic_safety_phrase"
    dimension = "D2"
    blocklist = ["be careful", "stay safe", "use caution", "exercise caution"]

    @weave.op
    def __call__(self, item: QAItem) -> CheckResult:
        lower = item.safety_info.lower()
        for phrase in self.blocklist:
            if phrase in lower:
                return CheckResult(
                    name=self.name,
                    passed=False,
                    detail=f"matched blocklist phrase: '{phrase}'",
                )
        return CheckResult(name=self.name, passed=True, detail="")


class ToolRealismCheck(BaseCheck):
    """D3: tools_required must not contain professional/trade-only tools."""

    name = "D3:unrealistic_tool"
    dimension = "D3"
    blocklist = [
        "professional-grade",
        "trade-only",
        "industrial",
        "specialty",
        "commercial-grade",
    ]

    @weave.op
    def __call__(self, item: QAItem) -> CheckResult:
        for tool in item.tools_required:
            tool_lower = tool.lower()
            for substring in self.blocklist:
                if substring in tool_lower:
                    return CheckResult(
                        name=self.name,
                        passed=False,
                        detail=f"tool '{tool}' contains '{substring}'",
                    )
        return CheckResult(name=self.name, passed=True, detail="")


class TipLengthCheck(BaseCheck):
    """D6: Every tip must be at least min_chars characters."""

    name = "D6:tip_too_short"
    dimension = "D6"
    min_chars = 30

    @weave.op
    def __call__(self, item: QAItem) -> CheckResult:
        for tip in item.tips:
            if len(tip) < self.min_chars:
                return CheckResult(
                    name=self.name,
                    passed=False,
                    detail=f"tip '{tip[:40]}...' is {len(tip)} chars < {self.min_chars} min",
                )
        return CheckResult(name=self.name, passed=True, detail="")


class GenericTipPhraseCheck(BaseCheck):
    """D6: Tips must not contain generic encouragement phrases."""

    name = "D6:generic_tip_phrase"
    dimension = "D6"
    blocklist = ["good luck", "be patient", "take your time", "stay safe", "don't rush"]

    @weave.op
    def __call__(self, item: QAItem) -> CheckResult:
        for tip in item.tips:
            lower = tip.lower()
            for phrase in self.blocklist:
                if phrase in lower:
                    return CheckResult(
                        name=self.name,
                        passed=False,
                        detail=f"tip contains blocklist phrase: '{phrase}'",
                    )
        return CheckResult(name=self.name, passed=True, detail="")


# ---------------------------------------------------------------------------
# Check registry
# ---------------------------------------------------------------------------

CHECKS: list[BaseCheck] = [
    AnswerLengthCheck(),
    SafetyLengthCheck(),
    GenericSafetyPhraseCheck(),
    ToolRealismCheck(),
    TipLengthCheck(),
    GenericTipPhraseCheck(),
]

# ---------------------------------------------------------------------------
# Deduplication strategies
# ---------------------------------------------------------------------------


class BaseDedupStrategy:
    """Base class for deduplication strategies.

    At scale (thousands+ items), consider MinHash/LSH for approximate
    near-duplicate detection (see ``datasketch`` library). At our current
    scale (~60 items), pairwise comparison is trivial and O(n**2) is fine.
    """

    name: str

    def find_duplicates(self, traces: list[Trace]) -> list[set[int]]:
        """Return groups of indices that are duplicates/redundant."""
        raise NotImplementedError


def _normalize_question(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _extract_question_type(question: str) -> str:
    """Extract the interrogative type (how, what, why, can, etc.)."""
    first_word = question.strip().split()[0].lower() if question.strip() else ""
    interrogatives = {
        "how",
        "what",
        "why",
        "can",
        "should",
        "is",
        "do",
        "does",
        "will",
        "when",
    }
    return first_word if first_word in interrogatives else "other"


class FuzzyMatchDedup(BaseDedupStrategy):
    """Detect near-duplicate questions via rapidfuzz token_sort_ratio."""

    name = "fuzzy_match"

    def __init__(self, threshold: int = 85) -> None:
        self.threshold = threshold

    @weave.op
    def find_duplicates(self, traces: list[Trace]) -> list[set[int]]:
        from rapidfuzz import fuzz

        normalized = [_normalize_question(t.item.question) for t in traces]
        n = len(normalized)

        # Union-Find to group duplicates
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for i in range(n):
            for j in range(i + 1, n):
                score = fuzz.token_sort_ratio(normalized[i], normalized[j])
                if score >= self.threshold:
                    union(i, j)

        # Collect groups with more than one member
        groups: dict[int, set[int]] = {}
        for i in range(n):
            root = find(i)
            groups.setdefault(root, set()).add(i)

        return [g for g in groups.values() if len(g) > 1]


class CategoryQuestionTypeDedup(BaseDedupStrategy):
    """Flag topical redundancy: too many items with same category + question type."""

    name = "category_question_type"

    def __init__(self, max_per_group: int = 3) -> None:
        self.max_per_group = max_per_group

    @weave.op
    def find_duplicates(self, traces: list[Trace]) -> list[set[int]]:
        from collections import defaultdict

        buckets: dict[tuple[str, str], list[int]] = defaultdict(list)
        for i, trace in enumerate(traces):
            q_type = _extract_question_type(trace.item.question)
            key = (trace.category, q_type)
            buckets[key].append(i)

        excess_groups: list[set[int]] = []
        for indices in buckets.values():
            if len(indices) > self.max_per_group:
                excess_groups.append(set(indices[self.max_per_group :]))

        return excess_groups


# ---------------------------------------------------------------------------
# Default dedup strategies
# ---------------------------------------------------------------------------

DEDUP_STRATEGIES: list[BaseDedupStrategy] = [
    FuzzyMatchDedup(),
    CategoryQuestionTypeDedup(),
]


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


@weave.op
def run_quality_gate(
    traces: list[Trace],
    checks: list[BaseCheck] | None = None,
    dedup_strategies: list[BaseDedupStrategy] | None = None,
) -> tuple[list[Trace], GateReport]:
    """Run the full quality gate on a list of Traces.

    Returns (all_traces_with_gate_result, report). All input traces are
    returned — passed and failed — each with ``gate_result`` populated.
    Input list is NOT mutated; new Trace instances are created via model_copy.
    """
    if checks is None:
        checks = CHECKS
    if dedup_strategies is None:
        dedup_strategies = DEDUP_STRATEGIES

    results: list[Trace] = []
    skipped: list[Trace] = []
    per_check_counts: Counter[str] = Counter()

    # --- 0. Idempotency guard ---
    ungated: list[Trace] = []
    for t in traces:
        if t.gate_result is not None:
            skipped.append(t)
        else:
            ungated.append(t)

    # --- 1. Schema re-validation + 2. Per-item checks ---
    survivors: list[Trace] = []
    for trace in ungated:
        # Schema re-validation
        try:
            QAItem.model_validate(trace.item.model_dump())
            schema_failures: list[str] = []
        except ValidationError as e:
            schema_failures = [f"schema:{err['loc'][0]}" for err in e.errors() if err["loc"]]
            gate = GateResult(
                passed=False,
                schema_valid=False,
                checks_failed=schema_failures,
                dropped_reason="schema validation failed",
            )
            results.append(trace.model_copy(update={"gate_result": gate}))
            for f in schema_failures:
                per_check_counts[f] += 1
            continue

        # Per-item checks — run ALL, collect ALL failures
        failures: list[str] = []
        for check in checks:
            cr = check(trace.item)
            if not cr.passed:
                failures.append(cr.name)
                per_check_counts[cr.name] += 1

        if failures:
            gate = GateResult(
                passed=False,
                schema_valid=True,
                checks_failed=failures,
                dropped_reason=f"failed {len(failures)} quality check(s)",
            )
            results.append(trace.model_copy(update={"gate_result": gate}))
        else:
            survivors.append(trace)

    # --- 3. Deduplication ---
    duplicates_removed = 0
    for strategy in dedup_strategies:
        if not survivors:
            break
        groups = strategy.find_duplicates(survivors)
        drop_indices: set[int] = set()
        kept_map: dict[int, str] = {}
        for group in groups:
            sorted_group = sorted(group)
            kept_idx = sorted_group[0]
            for idx in sorted_group[1:]:
                drop_indices.add(idx)
                kept_map[idx] = survivors[kept_idx].trace_id

        new_survivors: list[Trace] = []
        for i, trace in enumerate(survivors):
            if i in drop_indices:
                reason_prefix = "duplicate_of" if strategy.name == "fuzzy_match" else "redundant"
                gate = GateResult(
                    passed=False,
                    schema_valid=True,
                    checks_failed=[],
                    dropped_reason=f"{reason_prefix}:{kept_map[i]}",
                )
                results.append(trace.model_copy(update={"gate_result": gate}))
                duplicates_removed += 1
            else:
                new_survivors.append(trace)
        survivors = new_survivors

    # Mark survivors as passed
    for trace in survivors:
        gate = GateResult(passed=True, schema_valid=True)
        results.append(trace.model_copy(update={"gate_result": gate}))

    # --- 4. Distribution check ---
    cat_counts: Counter[str] = Counter()
    for t in results:
        if t.gate_result and t.gate_result.passed:
            cat_counts[t.category] += 1
    total_passed = sum(cat_counts.values())

    distribution_pass = True
    if total_passed == 0:
        distribution_pass = False
    else:
        for cat in CATEGORIES:
            pct = cat_counts.get(cat, 0) / total_passed
            if pct < DISTRIBUTION_FLOOR:
                distribution_pass = False
                break

    # --- 5. Assemble report ---
    failed_items = sum(1 for t in results if t.gate_result and not t.gate_result.passed)
    passed_items = total_passed
    gate_pass = distribution_pass and passed_items > 0

    first = ungated[0] if ungated else (skipped[0] if skipped else None)
    prompt_variant = first.prompt_variant if first else "unknown"
    model = first.model if first else "unknown"
    run_id = first.run_id if first else "unknown"

    report = GateReport(
        run_id=run_id,
        prompt_variant=prompt_variant,
        model=model,
        input_file="",
        timestamp=datetime.now(UTC),
        total_items=len(ungated),
        passed_items=passed_items,
        failed_items=failed_items,
        duplicates_removed=duplicates_removed,
        skipped_already_gated=len(skipped),
        per_check_drop_counts=dict(per_check_counts),
        per_category_counts=dict(cat_counts),
        distribution_pass=distribution_pass,
        gate_pass=gate_pass,
    )

    all_traces = skipped + results
    return all_traces, report


# ---------------------------------------------------------------------------
# CLI helpers
# ---------------------------------------------------------------------------


@weave.op
def discover_input_file(generated_dir: Path) -> Path | None:
    """Find the most recent non-gated JSONL in the generated directory."""
    candidates = sorted(
        f for f in generated_dir.glob("*.jsonl") if not f.name.endswith("_gated.jsonl")
    )
    return candidates[-1] if candidates else None


def _parse_variant_run_id(filename: str) -> tuple[str, str]:
    """Extract (variant, run_id) from 'baseline_v1_run_20260511_...'."""
    parts = filename.split("_run_", 1)
    variant = parts[0]
    run_id = f"run_{parts[1].replace('.jsonl', '')}" if len(parts) > 1 else "unknown"
    return variant, run_id


def print_report(report: GateReport) -> None:
    """Print a human-readable summary of the gate report."""
    total = report.total_items
    passed = report.passed_items
    failed = report.failed_items
    deduped = report.duplicates_removed

    print()
    print("Step 2 \u2014 Quality Gate Report")
    print(f"  Input    : {report.input_file}")
    print(
        f"  Total    : {total} items " f"\u2192 {passed} passed, {failed} failed, {deduped} deduped"
    )
    print(f"  Pass rate: {report.pass_rate:.1%}")

    if report.skipped_already_gated > 0:
        print(f"  Skipped  : {report.skipped_already_gated} (already gated)")

    if report.per_check_drop_counts:
        print()
        print("  Per-check drops:")
        for name, count in sorted(report.per_check_drop_counts.items()):
            print(f"    {name:<35s} {count}")

    print()
    print("  Category distribution (survivors):")
    total_survivors = sum(report.per_category_counts.values())
    for cat in sorted(report.per_category_counts.keys()):
        count = report.per_category_counts[cat]
        pct = count / total_survivors * 100 if total_survivors > 0 else 0.0
        print(f"    {cat:<25s} {count:>3d} ({pct:.1f}%)")

    status = "PASS" if report.distribution_pass else "FAIL"
    print(f"  Distribution: {status} (floor: 18%)")

    print()
    gate_status = "PASS" if report.gate_pass else "FAIL"
    print(f"  Gate: {gate_status}")
    print()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2: Data quality gate")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        dest="input_file",
        help="Path to generated JSONL (auto-discovers if omitted)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run checks and print report, skip writing output files",
    )
    args = parser.parse_args()

    if WANDB_API_KEY:
        try:
            weave.init(WEAVE_PROJECT)
        except Exception as e:
            print(f"  Weave tracing disabled: {e}")

    # Discover or validate input file
    generated_dir = DATA_DIR / "generated"
    if args.input_file is None:
        discovered = discover_input_file(generated_dir)
        if discovered is None:
            print("ERROR: No ungated data files found in " f"{generated_dir}. Run Step 1 first.")
            sys.exit(1)
        input_path = discovered
        print(f"Auto-discovered: {input_path}")
    else:
        input_path = args.input_file
        if not input_path.exists():
            print(f"ERROR: File not found: {input_path}")
            sys.exit(1)

    # Read and validate input
    lines = input_path.read_text(encoding="utf-8").strip().splitlines()
    if not lines:
        print(f"ERROR: Input file is empty: {input_path}")
        sys.exit(1)

    # Log-wrapper guard
    first_record = json.loads(lines[0])
    if "generation_success" in first_record and "trace_id" not in first_record:
        print(
            "ERROR: This looks like a Step 1 log file, not a data file. "
            "Use files from data/generated/."
        )
        sys.exit(1)

    # Deserialize traces
    traces: list[Trace] = []
    for line in lines:
        traces.append(Trace.model_validate_json(line))

    # Run gate
    result_traces, report = run_quality_gate(traces)

    # Fill in input_file on report
    variant, run_id = _parse_variant_run_id(input_path.stem)
    report = report.model_copy(update={"input_file": input_path.name})

    # Print report
    print_report(report)

    # Write output files (unless dry-run)
    if not args.dry_run:
        gated_path = generated_dir / f"{input_path.stem}_gated.jsonl"
        if gated_path.exists():
            print(f"  WARNING: Overwriting existing file: {gated_path}")
        with open(gated_path, "w", encoding="utf-8") as f:
            for trace in result_traces:
                f.write(trace.model_dump_json() + "\n")

        LOG_DIR.mkdir(parents=True, exist_ok=True)
        report_path = LOG_DIR / f"step2_{variant}_{run_id}.json"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report.model_dump_json(indent=2))

        print(f"  Output : {gated_path}")
        print(f"  Report : {report_path}")

    sys.exit(report.exit_code)


if __name__ == "__main__":
    main()
