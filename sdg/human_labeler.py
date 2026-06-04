"""Step 3: Human Labeling CLI.

Usage:
    python -m sdg.human_labeler                              # auto-discover input
    python -m sdg.human_labeler --input data/generated/x_gated.jsonl
    python -m sdg.human_labeler --dry-run                    # preview only, no output

The CLI walks the human labeler through each passing trace item, prompting
y/n answers on 6 quality dimensions (D1–D6) and writing HumanLabel records to
``data/labels/``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import TypedDict

import weave
from pydantic import ValidationError

from sdg.config import DATA_DIR, LOG_DIR, WANDB_API_KEY, WEAVE_PROJECT
from sdg.quality_gate import _parse_variant_run_id
from sdg.schemas import HumanLabel, QAItem, Trace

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


class DimensionPrompt(TypedDict):
    """Metadata for a single labeling dimension shown in the CLI."""

    label: str
    question: str
    fail_hint: str
    highlight_fields: tuple[str, ...]


DIMENSION_PROMPTS: dict[str, DimensionPrompt] = {
    "answer_completeness": DimensionPrompt(
        label="D1 — Answer Completeness",
        question="Does the answer contain enough detail to complete the repair end-to-end?",
        fail_hint=(
            "Fails when the answer stops short, omits key stages, or leaves the reader "
            "unable to finish the repair without external guidance."
        ),
        highlight_fields=("answer", "steps"),
    ),
    "safety_specificity": DimensionPrompt(
        label="D2 — Safety Specificity",
        question=("Does the safety info name the specific hazard AND the specific precaution?"),
        fail_hint=(
            "Fails when safety info uses generic phrases like 'be careful' or 'use caution' "
            "without naming the exact hazard and the exact protective action."
        ),
        highlight_fields=("safety_info",),
    ),
    "tool_realism": DimensionPrompt(
        label="D3 — Tool Realism",
        question=(
            "Are all tools something a homeowner owns or can buy at a hardware store "
            "for under $50?"
        ),
        fail_hint=(
            "Fails when any listed tool is professional-grade, specialty equipment, "
            "or otherwise unlikely for a typical homeowner to own or purchase cheaply."
        ),
        highlight_fields=("tools_required",),
    ),
    "scope_appropriateness": DimensionPrompt(
        label="D4 — Scope Appropriateness",
        question=(
            "Is this repair within realistic DIY capability? If professional help is needed, "
            "does the answer say so?"
        ),
        fail_hint=(
            "Fails when the answer provides amateur instructions for work that requires "
            "a licensed professional, or omits a professional-help recommendation for "
            "genuinely dangerous or code-regulated tasks."
        ),
        highlight_fields=("question", "answer"),
    ),
    "context_clarity": DimensionPrompt(
        label="D5 — Context Clarity",
        question=(
            "Do the question and answer provide enough context to understand the problem "
            "and solution?"
        ),
        fail_hint=(
            "Fails when the problem description is vague, the equipment is under-described, "
            "or the solution cannot be understood without significant assumed knowledge."
        ),
        highlight_fields=("question", "equipment_problem", "answer"),
    ),
    "tip_usefulness": DimensionPrompt(
        label="D6 — Tip Usefulness",
        question=(
            "Do the tips provide non-obvious, task-specific advice beyond what's in the steps?"
        ),
        fail_hint=(
            "Fails when tips merely restate steps, offer generic encouragement, or add no "
            "actionable information that isn't already covered in the main answer."
        ),
        highlight_fields=("tips",),
    ),
}

# ---------------------------------------------------------------------------
# Input parser
# ---------------------------------------------------------------------------


def parse_yn(raw: str) -> bool | str | None:
    """Parse a y/n/q keypress from the CLI prompt.

    Returns:
        True   — user entered y / yes
        False  — user entered n / no
        "quit" — user entered q / Q
        None   — unrecognised input (caller should re-prompt)
    """
    cleaned = raw.strip().lower()
    if cleaned in {"y", "yes"}:
        return True
    if cleaned in {"n", "no"}:
        return False
    if cleaned == "q":
        return "quit"
    return None


# ---------------------------------------------------------------------------
# ANSI color helpers
# ---------------------------------------------------------------------------

_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_UNDERLINE = "\033[4m"

# Rotating item colors — one per item, cycling through 6
_ITEM_COLORS: list[str] = [
    "\033[36m",  # cyan
    "\033[33m",  # yellow
    "\033[35m",  # magenta
    "\033[32m",  # green
    "\033[34m",  # blue
    "\033[91m",  # bright red
]

# Secondary highlight applied to content of fields relevant to the current dimension
_HIGHLIGHT = "\033[1;93m"  # bold + bright yellow


def _color(text: str, code: str) -> str:
    """Wrap *text* in an ANSI color code."""
    return f"{code}{text}{_RESET}"


def _bold(text: str) -> str:
    return f"{_BOLD}{text}{_RESET}"


def _dim(text: str) -> str:
    return f"{_DIM}{text}{_RESET}"


def _clear_screen() -> None:
    """Clear terminal and move cursor to top-left."""
    print("\033[2J\033[H", end="", flush=True)


def _term_width() -> int:
    """Return terminal width, defaulting to 80."""
    try:
        return os.get_terminal_size().columns
    except OSError:
        return 80


# ---------------------------------------------------------------------------
# Display formatting
# ---------------------------------------------------------------------------

_RUBRIC_SHORT = "D1=answer  D2=safety  D3=tools  D4=scope  D5=context  D6=tips"

_ANSWER_TRUNCATE_LEN = 200


def format_item_header(
    item_num: int,
    total: int,
    category: str,
    trace_id: str,
    item_color: str = "",
) -> str:
    """Return the top-of-screen header for a labeling item.

    Uses a full-width separator and compact rubric.
    """
    w = _term_width()
    title = f" Item {item_num}/{total} [{category}] {trace_id} "
    banner = _bold(_color(title.center(w, "\u2501"), item_color))
    rubric = _dim(_RUBRIC_SHORT)
    return f"{banner}\n{rubric}"


def format_full_item(
    item: QAItem,
    item_color: str = "",
    highlight_fields: tuple[str, ...] = (),
) -> str:
    """Return a complete multi-line display of all 7 QAItem fields, colorized.

    Fields listed in *highlight_fields* are rendered with a secondary
    highlight color so the reviewer's eye is drawn to the relevant content
    for the current dimension.
    """
    tools_str = ", ".join(item.tools_required)
    numbered_steps = "\n".join(f"    {i}. {step}" for i, step in enumerate(item.steps, start=1))
    tips_str = "\n".join(f"    \u2022 {tip}" for tip in item.tips)

    fields: list[tuple[str, str, str]] = [
        ("question", "Question:", item.question),
        ("equipment_problem", "Problem:", f" {item.equipment_problem}"),
        ("answer", "Answer:", f"  {item.answer}"),
        ("steps", "Steps:", f"\n{numbered_steps}"),
        ("tools_required", "Tools:", f"   {tools_str}"),
        ("safety_info", "Safety:", f"  {item.safety_info}"),
        ("tips", "Tips:", f"\n{tips_str}"),
    ]

    lines: list[str] = []
    for field_name, label, value in fields:
        if field_name in highlight_fields:
            lines.append(f"  {_color(label, item_color)} {_color(value, _HIGHLIGHT)}")
        else:
            lines.append(f"  {_color(label, item_color)} {value}")

    return "\n".join(lines)


def _format_progress(
    current_dim: str,
    results_so_far: dict[str, bool],
) -> str:
    """Return a compact progress bar.

    Example: ``[D1 \u2713 D2 \u2717 D3 \u25b8 D4 \u00b7 D5 \u00b7 D6 \u00b7]``.
    """
    parts: list[str] = []
    for dim_field in DIMENSION_FIELDS:
        prefix = _DIM_PREFIX[dim_field]
        if dim_field in results_so_far:
            if results_so_far[dim_field]:
                parts.append(_color(f"{prefix} \u2713", "\033[32m"))
            else:
                parts.append(_color(f"{prefix} \u2717", "\033[91m"))
        elif dim_field == current_dim:
            parts.append(_bold(f"{prefix} \u25b8"))
        else:
            parts.append(_dim(f"{prefix} \u00b7"))
    return "[" + "  ".join(parts) + "]"


def format_dimension_prompt(
    dim_field: str,
    item: QAItem,
    results_so_far: dict[str, bool] | None = None,
) -> str:
    """Return the prompt block for a single labeling dimension.

    Shows the progress bar, dimension label, question, and fail hint.
    The relevant fields are highlighted in the item display above — no
    content is reprinted here.
    """
    prompt_meta = DIMENSION_PROMPTS[dim_field]
    label = prompt_meta["label"]
    question = prompt_meta["question"]
    fail_hint = prompt_meta["fail_hint"]

    w = _term_width()
    sep = "\u2500" * w

    progress = _format_progress(dim_field, results_so_far or {})

    return (
        f"\n{sep}\n"
        f"{_bold(label)}  {progress}\n"
        f"\n"
        f"  {question}\n"
        f"\n"
        f"  {_dim(f'({fail_hint})')}\n"
        f"\n"
        f"  [y/n]: "
    )


def format_confirmation_summary(dims: dict[str, bool]) -> str:
    """Return a summary block showing PASS/FAIL per dimension and overall result.

    The overall line reads ``PASS (0 dims failed)`` or ``FAIL (N dims failed)``.
    Includes an action prompt at the end.
    """
    lines: list[str] = []
    failed = 0
    for field, passed in dims.items():
        label = DIMENSION_PROMPTS[field]["label"]
        if passed:
            verdict = _color("PASS", "\033[32m")
        else:
            verdict = _color("FAIL", "\033[91m")
            failed += 1
        lines.append(f"  {label}: {verdict}")

    overall = _color("PASS", "\033[32m") if failed == 0 else _color("FAIL", "\033[91m")
    lines.append(f"\nOverall: {overall} ({failed} dims failed)")
    lines.append("\n[Enter] next item | [r] re-label this item | [q] save & quit")
    return "\n".join(lines)


_DIM_PREFIX: dict[str, str] = {
    "answer_completeness": "D1",
    "safety_specificity": "D2",
    "tool_realism": "D3",
    "scope_appropriateness": "D4",
    "context_clarity": "D5",
    "tip_usefulness": "D6",
}


def format_exit_summary(
    labels: list[HumanLabel],
    items_total: int,
    label_path: Path,
    log_path: Path,
    avg_time_secs: float | None = None,
) -> str:
    """Return the CLI exit summary string.

    Shows labeled count, per-dimension fail counts (only dims with failures),
    overall pass/fail counts and pass rate, timing, and file paths.

    The header reads "Labeling complete" when all items are labeled,
    "Labeling saved" for a partial session.
    """
    n = len(labels)
    header = "Labeling complete" if n == items_total else "Labeling saved"

    pass_count = sum(1 for lbl in labels if lbl.overall_pass)
    fail_count = n - pass_count
    pass_rate = pass_count / n * 100 if n > 0 else 0.0

    lines: list[str] = [
        f"{header}: {n}/{items_total} items labeled.",
    ]

    # Per-dimension fail counts — omit section entirely if no failures
    dim_fails: Counter[str] = Counter()
    for lbl in labels:
        for dim in DIMENSION_FIELDS:
            if not getattr(lbl, dim):
                dim_fails[dim] += 1

    if dim_fails:
        lines.append("")
        lines.append("  Per-dimension fail counts:")
        for dim in DIMENSION_FIELDS:
            count = dim_fails[dim]
            if count > 0:
                prefix = _DIM_PREFIX[dim]
                lines.append(f"    {prefix} {dim:<28} {count}")

    lines.append("")
    lines.append(
        f"  Overall: {pass_count} passed, {fail_count} failed ({pass_rate:.1f}% pass rate)"
    )
    if avg_time_secs is not None:
        lines.append(f"  Avg time per item: {avg_time_secs:.0f}s")
    lines.append(f"  Labels: {label_path}")
    lines.append(f"  Log:    {log_path}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Data loading, validation, sampling, reconciliation
# ---------------------------------------------------------------------------


def discover_gated_file(generated_dir: Path) -> Path | None:
    """Find the most recent ``*_gated.jsonl`` file in the generated directory.

    Returns None if no gated files are found.
    """
    candidates = sorted(generated_dir.glob("*_gated.jsonl"))
    return candidates[-1] if candidates else None


def load_and_validate_traces(path: Path) -> list[Trace]:
    """Read a gated JSONL file and return only passing traces.

    Exits with code 1 on:
    - Empty file (no lines parse)
    - Any line that fails Trace validation (reports line number)
    - Zero passing items after filtering
    """
    traces: list[Trace] = []
    with path.open() as fh:
        for lineno, raw in enumerate(fh, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                trace = Trace.model_validate_json(raw)
            except (ValidationError, ValueError) as exc:
                print(
                    f"ERROR: Failed to parse Trace on line {lineno} of {path}: {exc}",
                    file=sys.stderr,
                )
                sys.exit(1)
            traces.append(trace)

    if not traces:
        print(f"ERROR: No traces found in {path}.", file=sys.stderr)
        sys.exit(1)

    passed = [t for t in traces if t.gate_result is not None and t.gate_result.passed]

    if not passed:
        print(
            f"ERROR: No passing traces in {path}. "
            "Run Step 2 (quality gate) to generate a gated file with passing items.",
            file=sys.stderr,
        )
        sys.exit(1)

    return passed


def load_existing_labels(path: Path) -> list[HumanLabel]:
    """Load existing human labels from a JSONL file for resume support.

    Returns an empty list if the file does not exist.
    Exits with code 1 on any corrupt/unparseable line (reports line number).
    """
    if not path.exists():
        return []

    labels: list[HumanLabel] = []
    with path.open() as fh:
        for lineno, raw in enumerate(fh, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                label = HumanLabel.model_validate_json(raw)
            except (ValidationError, ValueError) as exc:
                print(
                    f"ERROR: Failed to parse HumanLabel on line {lineno} of {path}: {exc}",
                    file=sys.stderr,
                )
                sys.exit(1)
            labels.append(label)

    return labels


def reconcile_labels(labels: list[HumanLabel], traces: list[Trace]) -> None:
    """Bidirectional reconciliation between label JSONL and gated trace file.

    Prints warnings (non-blocking) for:
    - Orphaned labels: trace_ids in labels not present in traces.
    - Phantom labels: traces with human_label != None whose trace_id is not
      in the label JSONL.
    """
    label_ids = {lbl.trace_id for lbl in labels}
    trace_ids = {t.trace_id for t in traces}

    # Labels → Traces: orphaned
    for orphan_id in sorted(label_ids - trace_ids):
        print(
            f"WARNING: Label for trace_id={orphan_id!r} has no matching trace "
            "in the gated file (orphaned label)."
        )

    # Traces → Labels: phantom
    for trace in traces:
        if trace.human_label is not None and trace.trace_id not in label_ids:
            print(
                f"WARNING: Trace trace_id={trace.trace_id!r} has human_label set "
                "but is not present in the label JSONL (phantom label)."
            )


def stratified_sample(
    traces: list[Trace],
    n: int | None,
    rng: random.Random,
) -> list[Trace]:
    """Return a stratified sample of ``n`` traces, proportional by category.

    - If ``n`` is None, returns all traces unchanged.
    - If ``n`` >= len(traces), warns and returns all traces.
    - Otherwise allocates ``round(n * cat_count / total)`` per category;
      the last category absorbs any rounding remainder.  Shuffles within
      each category using the provided ``rng``.
    """
    if n is None:
        return list(traces)

    total = len(traces)
    if n >= total:
        print(
            f"WARNING: Requested sample size {n} >= total traces {total}. " "Returning all traces."
        )
        return list(traces)

    # Group traces by category
    by_cat: defaultdict[str, list[Trace]] = defaultdict(list)
    for trace in traces:
        by_cat[trace.category].append(trace)

    categories = list(by_cat.keys())
    result: list[Trace] = []
    allocated = 0

    for idx, cat in enumerate(categories):
        cat_traces = list(by_cat[cat])
        rng.shuffle(cat_traces)

        take = n - allocated if idx == len(categories) - 1 else round(n * len(cat_traces) / total)

        take = min(take, len(cat_traces))
        result.extend(cat_traces[:take])
        allocated += take

    return result


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def append_label(label: HumanLabel, path: Path) -> None:
    """Append a single HumanLabel JSON line to *path*.

    Creates the file if it does not exist.  Flushes and fsyncs after write
    for crash safety.
    """
    with path.open("a") as fh:
        fh.write(label.model_dump_json() + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def rewrite_labels_atomic(labels: list[HumanLabel], path: Path) -> None:
    """Atomically rewrite *path* with *labels*.

    Writes to a tempfile in the same directory as *path* then uses
    ``os.replace()`` for an atomic rename.  On any exception the tempfile
    is removed and the exception is re-raised, leaving the original file
    untouched.
    """
    dir_ = path.parent
    tmp_fd, tmp_path_str = tempfile.mkstemp(dir=dir_, suffix=".tmp")
    tmp_path = Path(tmp_path_str)
    try:
        with os.fdopen(tmp_fd, "w") as fh:
            for label in labels:
                fh.write(label.model_dump_json() + "\n")
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    try:
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def update_gated_file(gated_path: Path, labels: list[HumanLabel]) -> None:
    """Update human_label on matching traces in *gated_path* and write atomically.

    Reads all traces from *gated_path*, applies any matching labels by
    ``trace_id``, and writes back atomically via a tempfile + ``os.replace()``.
    On exception the tempfile is removed and the exception is re-raised.
    """
    label_by_id: dict[str, HumanLabel] = {lbl.trace_id: lbl for lbl in labels}

    traces: list[Trace] = []
    with gated_path.open() as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            traces.append(Trace.model_validate_json(raw))

    updated: list[Trace] = []
    for trace in traces:
        if trace.trace_id in label_by_id:
            trace = trace.model_copy(update={"human_label": label_by_id[trace.trace_id]})
        updated.append(trace)

    dir_ = gated_path.parent
    tmp_fd, tmp_path_str = tempfile.mkstemp(dir=dir_, suffix=".tmp")
    tmp_path = Path(tmp_path_str)
    try:
        with os.fdopen(tmp_fd, "w") as fh:
            for trace in updated:
                fh.write(trace.model_dump_json() + "\n")
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    try:
        os.replace(tmp_path, gated_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def write_session_log(
    log_path: Path,
    input_file: Path,
    label_file: Path,
    timestamp_start: datetime,
    timestamp_end: datetime,
    items_labeled: int,
    items_skipped_resume: int,
    items_total: int,
    labels: list[HumanLabel],
) -> None:
    """Write a JSON session log to *log_path*.

    Computes overall pass/fail counts, per-dimension fail counts for all 6
    dimensions, and mean seconds per labeled item.  Creates parent
    directories if needed.
    """
    overall_pass_count = sum(1 for lbl in labels if lbl.overall_pass)
    overall_fail_count = len(labels) - overall_pass_count

    per_dim_fail_counts: dict[str, int] = {}
    for dim in DIMENSION_FIELDS:
        per_dim_fail_counts[dim] = sum(1 for lbl in labels if not getattr(lbl, dim))

    elapsed = (timestamp_end - timestamp_start).total_seconds()
    mean_seconds_per_item = elapsed / items_labeled if items_labeled > 0 else 0.0

    record = {
        "input_file": str(input_file),
        "label_file": str(label_file),
        "timestamp_start": timestamp_start.isoformat(),
        "timestamp_end": timestamp_end.isoformat(),
        "items_labeled": items_labeled,
        "items_skipped_resume": items_skipped_resume,
        "items_total": items_total,
        "overall_pass_count": overall_pass_count,
        "overall_fail_count": overall_fail_count,
        "per_dim_fail_counts": per_dim_fail_counts,
        "mean_seconds_per_item": mean_seconds_per_item,
    }

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as fh:
        json.dump(record, fh, indent=2)
        fh.write("\n")


# ---------------------------------------------------------------------------
# Weave-traced persistence
# ---------------------------------------------------------------------------


@weave.op
def save_label_with_trace(label: HumanLabel, label_path: Path) -> HumanLabel:
    """Append a HumanLabel to disk and attach Weave feedback metadata.

    Decorated with ``@weave.op`` so the save appears as a traced call.
    Attaches feedback with trace_id, overall_pass, and dims_failed.
    """
    append_label(label, label_path)

    dims_failed = [dim for dim in DIMENSION_FIELDS if not getattr(label, dim)]
    try:
        call = weave.get_current_call()
        if call is not None:
            call.feedback.add(
                "human_label",
                {
                    "trace_id": label.trace_id,
                    "overall_pass": label.overall_pass,
                    "dims_failed": dims_failed,
                },
            )
    except Exception:
        pass

    return label


# ---------------------------------------------------------------------------
# Interactive labeling helpers
# ---------------------------------------------------------------------------


def collect_dimension_labels(
    trace: Trace,
    item_num: int,
    total: int,
    item_color: str,
) -> dict[str, bool] | str:
    """Prompt the user for y/n on each of the 6 labeling dimensions.

    Clears and reprints the item before each dimension so the generated
    content stays visible at the top of the screen.

    Returns a dict mapping each DIMENSION_FIELD to a bool, or the string
    ``"quit"`` if the user presses ``q`` at any prompt.
    """
    dims: dict[str, bool] = {}
    for dim_field in DIMENSION_FIELDS:
        hi_fields = DIMENSION_PROMPTS[dim_field]["highlight_fields"]
        while True:
            _clear_screen()
            print(format_item_header(item_num, total, trace.category, trace.trace_id, item_color))
            print()
            print(format_full_item(trace.item, item_color, highlight_fields=hi_fields))
            prompt_text = format_dimension_prompt(dim_field, trace.item, dims)
            print(prompt_text, end="", flush=True)
            try:
                raw = input()
            except (KeyboardInterrupt, EOFError):
                return "quit"
            result = parse_yn(raw)
            if result == "quit":
                return "quit"
            if result is None:
                print("  Please enter y or n (or q to quit).")
                continue
            dims[dim_field] = bool(result)
            break
    return dims


def label_single_item(
    trace: Trace,
    item_num: int,
    total: int,
    label_path: Path,
    all_labels: list[HumanLabel],
    dry_run: bool,
    item_color: str = "",
) -> HumanLabel | str:
    """Interactively label one item, with re-label and confirm logic.

    Returns the resulting ``HumanLabel`` on success, or ``"quit"`` if the
    user requests an early exit.
    """
    while True:
        # Collect dimension labels (clears + reprints item per dimension)
        dims_result = collect_dimension_labels(trace, item_num, total, item_color)
        if dims_result == "quit":
            return "quit"
        dims: dict[str, bool] = dims_result  # type: ignore[assignment]

        # Show confirmation summary
        print()
        print(format_confirmation_summary(dims))
        print()

        try:
            confirm_raw = input().strip().lower()
        except (KeyboardInterrupt, EOFError):
            return "quit"

        if confirm_raw == "q":
            return "quit"
        if confirm_raw == "r":
            # Re-label: loop back to the top
            continue

        # Accept (Enter or any other key → treat as accept)
        label = HumanLabel(
            trace_id=trace.trace_id,
            timestamp=datetime.now(UTC),
            answer_completeness=dims["answer_completeness"],
            safety_specificity=dims["safety_specificity"],
            tool_realism=dims["tool_realism"],
            scope_appropriateness=dims["scope_appropriateness"],
            context_clarity=dims["context_clarity"],
            tip_usefulness=dims["tip_usefulness"],
        )

        # Verify linkage
        assert (
            label.trace_id == trace.trace_id
        ), f"trace_id mismatch: {label.trace_id!r} != {trace.trace_id!r}"

        if not dry_run:
            # Check if this is a re-label (trace_id already in all_labels)
            existing_ids = [lbl.trace_id for lbl in all_labels]
            if label.trace_id in existing_ids:
                # Replace existing label atomically
                updated = [label if lbl.trace_id == label.trace_id else lbl for lbl in all_labels]
                rewrite_labels_atomic(updated, label_path)
                # Update the in-memory list too
                for i, lbl in enumerate(all_labels):
                    if lbl.trace_id == label.trace_id:
                        all_labels[i] = label
                        break
            else:
                save_label_with_trace(label, label_path)
                all_labels.append(label)

        return label


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Step 3: Human labeling CLI entry point."""
    parser = argparse.ArgumentParser(description="Step 3: Human labeling CLI")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        dest="input_file",
        help="Path to gated JSONL file (auto-discovers if omitted)",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Number of items to label (stratified sample; labels all if omitted)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview labeling without writing output files",
    )
    args = parser.parse_args()

    # Weave init (same pattern as generator.py and quality_gate.py)
    if WANDB_API_KEY:
        try:
            weave.init(WEAVE_PROJECT)
        except Exception as e:
            print(f"  Weave tracing disabled: {e}")

    # Auto-discover or validate input file
    generated_dir = DATA_DIR / "generated"
    if args.input_file is None:
        discovered = discover_gated_file(generated_dir)
        if discovered is None:
            print(
                f"ERROR: No gated data files found in {generated_dir}. " "Run Step 2 first.",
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

    # Load and validate traces (exits on error)
    traces = load_and_validate_traces(input_path)

    # Create data/labels/ directory
    labels_dir = DATA_DIR / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    # Derive label file path
    stem = input_path.stem.replace("_gated", "")  # e.g. "baseline_v0_run_20260513_..."
    label_path = labels_dir / f"human_{stem}.jsonl"

    # Derive session log path
    variant, run_id = _parse_variant_run_id(stem)
    log_path = LOG_DIR / f"step3_{variant}_{run_id}.json"

    # Load existing labels and reconcile
    all_labels: list[HumanLabel] = load_existing_labels(label_path)
    reconcile_labels(all_labels, traces)

    # Filter to unlabeled traces
    labeled_ids = {lbl.trace_id for lbl in all_labels}
    unlabeled = [t for t in traces if t.trace_id not in labeled_ids]

    # Apply stratified sample
    rng = random.Random()
    to_label = stratified_sample(unlabeled, args.sample, rng)

    # Report resume status or item count
    items_skipped_resume = len(all_labels)
    if items_skipped_resume > 0:
        print(f"Resuming: {items_skipped_resume} already labeled, " f"{len(to_label)} remaining.")
    else:
        print(f"Starting: {len(to_label)} items to label.")

    if not to_label:
        print("Nothing to label. Exiting.")
        return

    total_items = items_skipped_resume + len(to_label)

    # Session timing — start when first item is displayed
    session_start: datetime | None = None
    items_labeled_this_session = 0

    try:
        for idx, trace in enumerate(to_label, start=1):
            if session_start is None:
                session_start = datetime.now(UTC)

            item_color = _ITEM_COLORS[(idx - 1) % len(_ITEM_COLORS)]

            result = label_single_item(
                trace=trace,
                item_num=items_skipped_resume + idx,
                total=total_items,
                label_path=label_path,
                all_labels=all_labels,
                dry_run=args.dry_run,
                item_color=item_color,
            )

            if result == "quit":
                break

            items_labeled_this_session += 1

    except (KeyboardInterrupt, EOFError):
        print("\nInterrupted.")

    # On exit: update gated file and write session log (unless dry-run)
    if not args.dry_run and all_labels:
        update_gated_file(input_path, all_labels)

        if session_start is not None:
            session_end = datetime.now(UTC)
            write_session_log(
                log_path=log_path,
                input_file=input_path,
                label_file=label_path,
                timestamp_start=session_start,
                timestamp_end=session_end,
                items_labeled=items_labeled_this_session,
                items_skipped_resume=items_skipped_resume,
                items_total=total_items,
                labels=all_labels,
            )

    avg_time: float | None = None
    if session_start is not None and items_labeled_this_session > 0:
        session_end_ts = datetime.now(UTC)
        elapsed = (session_end_ts - session_start).total_seconds()
        avg_time = elapsed / items_labeled_this_session

    print()
    print(
        format_exit_summary(
            labels=all_labels,
            items_total=total_items,
            label_path=label_path,
            log_path=log_path,
            avg_time_secs=avg_time,
        )
    )


if __name__ == "__main__":
    main()
