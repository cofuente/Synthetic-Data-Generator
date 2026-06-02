"""Step 4: LLM-as-Judge — score gated items on 6 quality dimensions."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import sys
import tempfile
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import instructor
import openai
import weave
from instructor.core import InstructorRetryException
from pydantic import BaseModel, Field, ValidationError

from sdg.config import (
    API_RETRY_ATTEMPTS,
    API_RETRY_BASE_DELAY,
    DATA_DIR,
    DEFAULT_JUDGE_MODEL,
    DEFAULT_JUDGE_SCHEMA_RETRIES,
    DEFAULT_JUDGE_TEMPERATURE,
    DEFAULT_JUDGE_VARIANT,
    LOG_DIR,
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    PROMPTS_DIR,
    REQUEST_DELAY,
    WANDB_API_KEY,
    WEAVE_PROJECT,
)
from sdg.human_labeler import discover_gated_file, load_and_validate_traces
from sdg.prompt_loader import load_prompt
from sdg.quality_gate import _parse_variant_run_id
from sdg.schemas import JudgeLabel, QAItem


class JudgeResponse(BaseModel):
    """Structured output returned by the LLM judge.

    Fields are ordered as interleaved reasoning/bool pairs so the model
    produces chain-of-thought before committing to each binary verdict.
    The ``min_length=20`` constraint on reasoning fields rejects degenerate
    one-word outputs at validation time.
    """

    d1_reasoning: str = Field(min_length=20)
    d1_answer_completeness: bool

    d2_reasoning: str = Field(min_length=20)
    d2_safety_specificity: bool

    d3_reasoning: str = Field(min_length=20)
    d3_tool_realism: bool

    d4_reasoning: str = Field(min_length=20)
    d4_scope_appropriateness: bool

    d5_reasoning: str = Field(min_length=20)
    d5_context_clarity: bool

    d6_reasoning: str = Field(min_length=20)
    d6_tip_usefulness: bool


def extract_judge_label(
    response: JudgeResponse,
    trace_id: str,
    prompt_version: str,
    model: str,
) -> JudgeLabel:
    """Convert a JudgeResponse into a JudgeLabel with metadata.

    Pulls the 6 boolean dimension verdicts from *response* into a
    ``JudgeLabel``, attaching the current UTC timestamp, prompt version,
    and model identifier.

    Args:
        response: Validated judge output from the LLM.
        trace_id: Identifier of the QAItem trace being judged.
        prompt_version: Prompt template version string (e.g. ``"judge_v1"``).
        model: OpenRouter model slug used for this call.

    Returns:
        A fully-populated ``JudgeLabel`` with ``overall_pass`` computed
        automatically by the model's ``@computed_field``.
    """
    return JudgeLabel(
        trace_id=trace_id,
        timestamp=datetime.now(UTC),
        answer_completeness=response.d1_answer_completeness,
        safety_specificity=response.d2_safety_specificity,
        tool_realism=response.d3_tool_realism,
        scope_appropriateness=response.d4_scope_appropriateness,
        context_clarity=response.d5_context_clarity,
        tip_usefulness=response.d6_tip_usefulness,
        judge_prompt_version=prompt_version,
        judge_model=model,
    )


def format_item_for_judge(item: QAItem) -> str:
    """Format a QAItem as labeled text for inclusion in the judge prompt.

    Produces a human-readable block with all 7 fields clearly labeled.
    Steps are numbered (``1. …``) and tips are bulleted (``- …``).
    Tools are joined with ``", "``.

    Args:
        item: The QAItem to format.

    Returns:
        A multi-line string ready to be embedded in the judge system/user prompt.
    """
    numbered_steps = "\n".join(f"  {i}. {step}" for i, step in enumerate(item.steps, start=1))
    bulleted_tips = "\n".join(f"  - {tip}" for tip in item.tips)
    tools_str = ", ".join(item.tools_required)

    return (
        f"Question: {item.question}\n"
        f"Equipment Problem: {item.equipment_problem}\n"
        f"Answer: {item.answer}\n"
        f"Steps:\n{numbered_steps}\n"
        f"Tools Required: {tools_str}\n"
        f"Safety Info: {item.safety_info}\n"
        f"Tips:\n{bulleted_tips}"
    )


# ---------------------------------------------------------------------------
# Judging with retry
# ---------------------------------------------------------------------------


def _extract_token_usage(completion: Any) -> dict[str, int] | None:
    """Extract token usage from the raw completion object.

    Returns a dict with ``prompt_tokens`` and ``completion_tokens``, or
    ``None`` if the completion object doesn't expose a ``usage`` attribute.
    """
    try:
        usage = completion.usage
        return {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
        }
    except (AttributeError, TypeError):
        return None


@weave.op
def judge_item(
    client: Any,
    *,
    system_prompt: str,
    item_text: str,
    model: str,
    temperature: float,
    schema_retries: int,
) -> tuple[JudgeResponse | None, dict[str, int] | None, str | None]:
    """Judge one QAItem with two-layer retry.

    Sends *item_text* to the LLM judge and returns structured scores.

    Args:
        client: An instructor-patched OpenAI-compatible client.
        system_prompt: The judge system prompt string.
        item_text: Pre-formatted item text produced by :func:`format_item_for_judge`.
        model: OpenRouter model slug (e.g. ``"openai/gpt-4o"``).
        temperature: Sampling temperature for the judge call.
        schema_retries: Number of instructor-level schema retries before raising
            ``InstructorRetryException``.

    Returns:
        A 3-tuple ``(response, token_usage, error)``.  On success *error* is
        ``None``.  On failure *response* and *token_usage* are ``None``.
    """
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": ("Evaluate the following DIY repair Q&A item:\n\n" f"{item_text}"),
        },
    ]

    last_error: str | None = None

    for attempt in range(API_RETRY_ATTEMPTS):
        try:
            response, completion = client.chat.completions.create_with_completion(
                model=model,
                messages=messages,
                response_model=JudgeResponse,
                temperature=temperature,
                max_retries=schema_retries,
            )
            token_usage = _extract_token_usage(completion)
            return response, token_usage, None

        except InstructorRetryException as e:
            # Schema validation exhausted — content problem, not retryable
            return None, None, f"InstructorRetryException: {e}"

        except openai.RateLimitError as e:
            retry_after = getattr(e.response, "headers", {}).get("retry-after")
            base_wait = API_RETRY_BASE_DELAY * (2**attempt)
            if retry_after:
                base_wait = max(base_wait, float(retry_after))
            wait = base_wait + random.uniform(0, 1)
            last_error = f"RateLimitError: {e}"
            print(
                f"    [rate limit] attempt {attempt + 1}/{API_RETRY_ATTEMPTS}"
                f" — waiting {wait:.1f}s"
            )
            time.sleep(wait)

        except (openai.APIConnectionError, openai.APITimeoutError) as e:
            wait = API_RETRY_BASE_DELAY * (2**attempt) + random.uniform(0, 1)
            last_error = f"{type(e).__name__}: {e}"
            print(
                f"    [api error] attempt {attempt + 1}/{API_RETRY_ATTEMPTS}"
                f" — waiting {wait:.1f}s"
            )
            time.sleep(wait)

        except Exception as e:
            # Unexpected error — do not retry, log full traceback
            tb = traceback.format_exc()
            return None, None, f"{type(e).__name__}: {e}\n{tb}"

    return None, None, last_error


# ---------------------------------------------------------------------------
# Dimension metadata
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
# File I/O helpers
# ---------------------------------------------------------------------------


def load_existing_judge_labels(path: Path) -> list[JudgeLabel]:
    """Load existing judge labels from a JSONL file for resume support.

    Returns an empty list if the file does not exist.
    Exits with code 1 on any corrupt/unparseable line (reports line number).
    """
    if not path.exists():
        return []

    labels: list[JudgeLabel] = []
    with path.open() as fh:
        for lineno, raw in enumerate(fh, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                label = JudgeLabel.model_validate_json(raw)
            except (ValidationError, ValueError) as exc:
                print(
                    f"ERROR: Failed to parse JudgeLabel on line {lineno} of {path}: {exc}",
                    file=sys.stderr,
                )
                sys.exit(1)
            labels.append(label)

    return labels


def append_judge_label(label: JudgeLabel, path: Path) -> None:
    """Append a single JudgeLabel JSON line to *path*.

    Creates the file if it does not exist.  Flushes and fsyncs after write
    for crash safety.
    """
    with path.open("a") as fh:
        fh.write(label.model_dump_json() + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def rewrite_judge_labels_atomic(labels: list[JudgeLabel], path: Path) -> None:
    """Atomically rewrite *path* with *labels*.

    Writes to a tempfile in the same directory as *path* then uses
    ``os.replace()`` for an atomic rename.  On any exception the tempfile
    is removed and the exception is re-raised, leaving the original file
    untouched.
    """
    tmp_fd, tmp_path_str = tempfile.mkstemp(dir=path.parent, suffix=".tmp", prefix=path.stem)
    tmp = Path(tmp_path_str)
    try:
        with os.fdopen(tmp_fd, "w") as fh:
            for label in labels:
                fh.write(label.model_dump_json() + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


# ---------------------------------------------------------------------------
# Orchestration helpers
# ---------------------------------------------------------------------------


def format_exit_summary(
    *,
    labels: list[JudgeLabel],
    elapsed_secs: float,
    total_tokens: int,
    label_path: Path,
    log_path: Path,
) -> str:
    """Return the run exit summary string.

    Shows total judged/passed/failed, per-dimension pass rates in 2 rows of 3,
    overall pass rate, elapsed time, total tokens, and output file paths.
    """
    total = len(labels)
    passed = sum(1 for lbl in labels if lbl.overall_pass)
    failed = total - passed
    overall_rate = passed / total * 100 if total > 0 else 0.0
    avg = elapsed_secs / total if total > 0 else 0.0

    lines: list[str] = [
        f"Results: {total} judged, {passed} passed, {failed} failed",
    ]

    # Per-dimension pass rates — 2 rows of 3
    dim_list = list(DIMENSION_FIELDS)
    for row_start in (0, 3):
        row_dims = dim_list[row_start : row_start + 3]
        parts: list[str] = []
        for dim in row_dims:
            dim_passed = sum(1 for lbl in labels if getattr(lbl, dim))
            rate = dim_passed / total * 100 if total > 0 else 0.0
            short = DIMENSION_SHORT[dim]
            parts.append(f"{short} pass rate: {rate:.1f}%")
        lines.append("  " + "  ".join(parts))

    lines.append(f"  Overall pass rate: {overall_rate:.1f}%")
    lines.append(f"  Elapsed: {elapsed_secs:.0f}s ({avg:.1f}s/item avg)")
    lines.append(f"  Total tokens: {total_tokens:,}")
    lines.append(f"  Output: {label_path}")
    lines.append(f"  Log:    {log_path}")

    return "\n".join(lines)


def write_judge_log_line(
    fh: Any,
    *,
    trace_id: str,
    response: JudgeResponse | None,
    label: JudgeLabel | None,
    token_usage: dict[str, int] | None,
    error: str | None,
    elapsed_item_secs: float,
) -> None:
    """Write one JSONL log line for a single judge call.

    Record always has ``trace_id``, ``judge_success``, and ``elapsed_secs``.
    On success: ``response`` (as dict) and ``label`` (as dict) and ``token_usage``.
    On failure: ``error``.
    """
    record: dict[str, Any] = {
        "trace_id": trace_id,
        "judge_success": error is None,
        "elapsed_secs": elapsed_item_secs,
    }
    if response is not None:
        record["response"] = response.model_dump()
    if label is not None:
        record["label"] = json.loads(label.model_dump_json())
    if token_usage is not None:
        record["token_usage"] = token_usage
    if error is not None:
        record["error"] = error

    fh.write(json.dumps(record) + "\n")
    fh.flush()


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


@weave.op
def run_judge(
    input_path: Path,
    variant: str = DEFAULT_JUDGE_VARIANT,
    force: bool = False,
) -> tuple[list[JudgeLabel], int]:
    """Run the LLM judge over all passing traces in *input_path*.

    Args:
        input_path: Path to a ``*_gated.jsonl`` file produced by Step 2.
        variant: Prompt variant name (selects ``prompts/judge/{variant}.md``).
        force: If True, re-judge all items and atomically rewrite the label file.

    Returns:
        A tuple of ``(labels, total_tokens)`` for all judged items (including
        previously loaded ones in resume mode).
    """
    # Validate API key
    if not OPENROUTER_API_KEY:
        print("ERROR: OPENROUTER_API_KEY is not set.", file=sys.stderr)
        sys.exit(1)

    # Load prompt
    prompt_path = PROMPTS_DIR / "judge" / f"{variant}.md"
    frontmatter, system_prompt = load_prompt(prompt_path)

    # Extract meta fields from frontmatter
    temperature: float = float(frontmatter.get("temperature", DEFAULT_JUDGE_TEMPERATURE))
    schema_retries: int = int(frontmatter.get("schema_retries", DEFAULT_JUDGE_SCHEMA_RETRIES))
    model: str = str(frontmatter.get("model", DEFAULT_JUDGE_MODEL))
    prompt_variant: str = str(frontmatter.get("variant", variant))

    # Load traces
    traces = load_and_validate_traces(input_path)

    # Derive output paths
    labels_dir = DATA_DIR / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    stem = input_path.stem.replace("_gated", "")
    label_path = labels_dir / f"judge_{prompt_variant}_{stem}.jsonl"
    _, run_id = _parse_variant_run_id(stem)
    log_path = LOG_DIR / f"step4_{prompt_variant}_{run_id}.jsonl"

    # Load existing labels
    existing_labels = load_existing_judge_labels(label_path)
    labeled_ids = {lbl.trace_id for lbl in existing_labels}

    # Determine items to judge
    to_judge = traces if force else [t for t in traces if t.trace_id not in labeled_ids]

    # Warn if human labels are missing
    human_label_path = labels_dir / f"human_{stem}.jsonl"
    if not human_label_path.exists():
        print(
            f"WARNING: No human labels found at {human_label_path}. "
            "Agreement metrics will not be available."
        )

    # Print header
    resume_or_force = ""
    if force:
        resume_or_force = " [force rewrite]"
    elif existing_labels:
        resume_or_force = f" [resuming: {len(existing_labels)} already judged]"

    print(f"Step 4: LLM-as-Judge — variant={prompt_variant}, model={model}")
    print(f"  Input: {input_path}")
    print(f"  Items: {len(to_judge)} to judge{resume_or_force}")

    # Early exit if nothing to do
    if not to_judge:
        total_tokens = 0
        all_labels = existing_labels
        summary = format_exit_summary(
            labels=all_labels,
            elapsed_secs=0.0,
            total_tokens=total_tokens,
            label_path=label_path,
            log_path=log_path,
        )
        print(summary)
        return all_labels, total_tokens

    # Create Instructor client
    client = instructor.from_openai(
        openai.OpenAI(
            base_url=OPENROUTER_BASE_URL,
            api_key=OPENROUTER_API_KEY,
        )
    )

    # Weave init
    if WANDB_API_KEY:
        try:
            weave.init(WEAVE_PROJECT)
        except Exception as e:
            print(f"  Weave tracing disabled: {e}")

    # Run judging loop
    new_labels: list[JudgeLabel] = []
    total_tokens = 0
    run_start = time.monotonic()

    n_total = len(to_judge)

    with log_path.open("a") as log_fh:
        try:
            for idx, trace in enumerate(to_judge, start=1):
                item_start = time.monotonic()
                item_text = format_item_for_judge(trace.item)

                response, token_usage, error = judge_item(
                    client,
                    system_prompt=system_prompt,
                    item_text=item_text,
                    model=model,
                    temperature=temperature,
                    schema_retries=schema_retries,
                )

                item_elapsed = time.monotonic() - item_start

                if error is None and response is not None:
                    label = extract_judge_label(
                        response=response,
                        trace_id=trace.trace_id,
                        prompt_version=prompt_variant,
                        model=model,
                    )
                    if token_usage:
                        total_tokens += token_usage.get("prompt_tokens", 0)
                        total_tokens += token_usage.get("completion_tokens", 0)

                    # Progress line
                    passed_dims = sum(1 for dim in DIMENSION_FIELDS if getattr(label, dim))
                    if label.overall_pass:
                        status = f"PASS ({passed_dims}/6)"
                    else:
                        failed_dims = [
                            DIMENSION_SHORT[dim]
                            for dim in DIMENSION_FIELDS
                            if not getattr(label, dim)
                        ]
                        status = f"FAIL ({passed_dims}/6: {', '.join(failed_dims)})"

                    print(f"  [{idx}/{n_total}] {trace.trace_id} ... {status}")

                    write_judge_log_line(
                        log_fh,
                        trace_id=trace.trace_id,
                        response=response,
                        label=label,
                        token_usage=token_usage,
                        error=None,
                        elapsed_item_secs=item_elapsed,
                    )

                    if force:
                        new_labels.append(label)
                    else:
                        append_judge_label(label, label_path)
                        existing_labels.append(label)

                else:
                    print(f"  [{idx}/{n_total}] {trace.trace_id} ... ERROR: {error}")
                    write_judge_log_line(
                        log_fh,
                        trace_id=trace.trace_id,
                        response=None,
                        label=None,
                        token_usage=None,
                        error=error,
                        elapsed_item_secs=item_elapsed,
                    )

                # Rate-limit delay — skip after last item
                if idx < n_total:
                    time.sleep(REQUEST_DELAY)

        except KeyboardInterrupt:
            print("\n  Interrupted — saving progress.")

    # Force mode: atomic rewrite
    if force:
        all_labels = new_labels
        rewrite_judge_labels_atomic(all_labels, label_path)
    else:
        all_labels = existing_labels

    elapsed_total = time.monotonic() - run_start

    summary = format_exit_summary(
        labels=all_labels,
        elapsed_secs=elapsed_total,
        total_tokens=total_tokens,
        label_path=label_path,
        log_path=log_path,
    )
    print(summary)

    return all_labels, total_tokens


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    """Build and return the argument parser for the llm_judge CLI."""
    parser = argparse.ArgumentParser(description="Step 4: LLM-as-Judge scoring")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        dest="input_file",
        help="Path to a *_gated.jsonl file; auto-discovered if omitted",
    )
    parser.add_argument(
        "--variant",
        default=DEFAULT_JUDGE_VARIANT,
        help="Judge prompt variant name (must match a file in prompts/judge/)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-judge all items, overwriting any existing labels",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview what would be judged without making any API calls",
    )
    return parser


def main() -> None:
    """CLI entry point for Step 4: LLM-as-Judge."""
    args = _build_parser().parse_args()

    if WANDB_API_KEY:
        try:
            weave.init(WEAVE_PROJECT)
        except Exception as e:
            print(f"  Weave tracing disabled: {e}")

    # Resolve input file
    if args.input_file is None:
        input_path = discover_gated_file(DATA_DIR / "generated")
        if input_path is None:
            print(
                "ERROR: No *_gated.jsonl file found in"
                f" {DATA_DIR / 'generated'}. Use --input to specify one.",
                file=sys.stderr,
            )
            sys.exit(1)
    else:
        input_path = args.input_file
        if not input_path.exists():
            print(
                f"ERROR: Input file not found: {input_path}",
                file=sys.stderr,
            )
            sys.exit(1)

    if args.dry_run:
        traces = load_and_validate_traces(input_path)

        # Derive label path (same logic as run_judge)
        labels_dir = DATA_DIR / "labels"
        stem = input_path.stem.replace("_gated", "")
        label_path = labels_dir / f"judge_{args.variant}_{stem}.jsonl"

        existing_labels = load_existing_judge_labels(label_path)
        labeled_ids = {lbl.trace_id for lbl in existing_labels}

        print("Step 4 — LLM Judge (DRY RUN)")
        for trace in traces:
            if trace.trace_id in labeled_ids:
                status = "would-re-judge" if args.force else "already-judged"
            else:
                status = "would-judge"
            print(f"  {trace.trace_id} [{trace.category}] — {status}")

        print(f"Total: {len(traces)}")
        return

    all_labels, _total_tokens = run_judge(
        input_path,
        variant=args.variant,
        force=args.force,
    )

    # Count API failures: traces that were in to_judge but not in all_labels
    traces = load_and_validate_traces(input_path)
    labeled_ids = {lbl.trace_id for lbl in all_labels}
    api_failures = [t for t in traces if t.trace_id not in labeled_ids]

    if api_failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
