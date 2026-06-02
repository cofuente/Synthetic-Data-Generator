"""Step 1: Synthetic Q&A generation using Groq + Instructor.

Usage:
    python -m sdg.generator                           # baseline_v2, 12/category
    python -m sdg.generator --variant corrected_v1    # different prompt
    python -m sdg.generator --per-category 3          # quick test run
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import traceback
import uuid
from datetime import UTC, datetime
from typing import IO, Any, Literal

import instructor
import weave
from groq import APIConnectionError, APITimeoutError, Groq, RateLimitError
from instructor.core import InstructorRetryException
from pydantic import BaseModel

from sdg.config import (
    API_RETRY_ATTEMPTS,
    API_RETRY_BASE_DELAY,
    DATA_DIR,
    DEFAULT_ITEMS_PER_CATEGORY,
    DEFAULT_MODEL,
    DEFAULT_SCHEMA_RETRIES,
    DEFAULT_TEMPERATURE,
    GROQ_API_KEY,
    LOG_DIR,
    PROMPTS_DIR,
    REQUEST_DELAY,
    WANDB_API_KEY,
    WEAVE_PROJECT,
)
from sdg.prompt_loader import load_category_contexts, load_prompt
from sdg.schemas import CATEGORIES, Category, QAItem, Trace

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class GenerationFailure(BaseModel):
    """Logged when an item fails after all retries."""

    trace_id: str
    run_id: str
    category: Category
    prompt_variant: str
    model: str
    timestamp: datetime
    generation_success: Literal[False] = False
    error: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_run_id() -> str:
    """Mint a run ID: run_YYYYMMDD_HHMMSS_xxxx (4-char random hex suffix)."""
    now = datetime.now(UTC)
    suffix = uuid.uuid4().hex[:4]
    return f"run_{now.strftime('%Y%m%d_%H%M%S')}_{suffix}"


def write_log_line(
    f: IO[str],
    *,
    trace: Trace | None = None,
    failure: GenerationFailure | None = None,
    token_usage: dict[str, int] | None = None,
) -> None:
    """Write one JSONL line to the log file with the success/failure wrapper."""
    if trace is not None:
        record: dict[str, Any] = {
            "generation_success": True,
            "trace": trace.model_dump(mode="json"),
        }
        if token_usage:
            record["token_usage"] = token_usage
    elif failure is not None:
        record = failure.model_dump(mode="json")
    else:
        return
    f.write(json.dumps(record) + "\n")
    f.flush()


def write_data_line(f: IO[str], trace: Trace) -> None:
    """Write one Trace as JSONL to the data file."""
    f.write(json.dumps(trace.model_dump(mode="json")) + "\n")
    f.flush()


# ---------------------------------------------------------------------------
# Generation with retry
# ---------------------------------------------------------------------------


def _extract_token_usage(completion: Any) -> dict[str, int] | None:
    """Extract token usage from the raw completion object."""
    try:
        usage = completion.usage
        return {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
        }
    except (AttributeError, TypeError):
        return None


@weave.op
def generate_item(
    client: Any,
    *,
    system_prompt: str,
    category_context: str,
    model: str,
    temperature: float,
    schema_retries: int,
) -> tuple[QAItem | None, dict[str, int] | None, str | None]:
    """Generate one QAItem with two-layer retry.

    Returns (item, token_usage, error). On success error is None.
    On failure item and token_usage are None.
    """
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                "Generate a DIY repair Q&A item for this category:\n\n" f"{category_context}"
            ),
        },
    ]

    last_error: str | None = None

    for attempt in range(API_RETRY_ATTEMPTS):
        try:
            item, completion = client.chat.completions.create_with_completion(
                model=model,
                messages=messages,
                response_model=QAItem,
                temperature=temperature,
                max_retries=schema_retries,
            )
            token_usage = _extract_token_usage(completion)
            return item, token_usage, None

        except InstructorRetryException as e:
            # Schema validation exhausted — content problem, not retryable
            return None, None, f"InstructorRetryException: {e}"

        except RateLimitError as e:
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

        except (APIConnectionError, APITimeoutError) as e:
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
# Orchestrator
# ---------------------------------------------------------------------------


@weave.op
def run_generation(
    variant: str = "baseline_v2",
    items_per_category: int = DEFAULT_ITEMS_PER_CATEGORY,
) -> tuple[list[Trace], int]:
    """Generate items across all 5 categories.

    Returns (successful_traces, failure_count).
    """
    # Validate API key
    if not GROQ_API_KEY:
        print("ERROR: GROQ_API_KEY is not set in .env")
        sys.exit(1)

    # Load prompt
    prompt_path = PROMPTS_DIR / "generator" / f"{variant}.md"
    meta, system_prompt = load_prompt(prompt_path)

    temperature: float = DEFAULT_TEMPERATURE
    schema_retries: int = DEFAULT_SCHEMA_RETRIES
    model: str = DEFAULT_MODEL
    prompt_variant: str = meta.get("variant", variant)

    # Load category contexts (fail fast if any missing)
    context_dir = PROMPTS_DIR / "category_context"
    contexts = load_category_contexts(context_dir)

    # Create output directories
    generated_dir = DATA_DIR / "generated"
    generated_dir.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    # Mint run ID
    run_id = make_run_id()

    # Create Instructor client
    client = instructor.from_groq(Groq(api_key=GROQ_API_KEY))

    total = len(CATEGORIES) * items_per_category
    print("Step 1 — Generation")
    print(f"  Variant : {prompt_variant}")
    print(f"  Model   : {model}")
    print(
        f"  Items   : {items_per_category}/category"
        f" x {len(CATEGORIES)} categories = {total} total"
    )
    print(f"  Run ID  : {run_id}")
    print()

    data_file_path = generated_dir / f"{prompt_variant}_{run_id}.jsonl"
    log_file_path = LOG_DIR / f"step1_{prompt_variant}_{run_id}.jsonl"

    successful: list[Trace] = []
    failure_count = 0
    gen_start = time.monotonic()
    items_done = 0

    try:
        with (
            open(data_file_path, "a", encoding="utf-8") as data_f,
            open(log_file_path, "a", encoding="utf-8") as log_f,
        ):
            for cat_idx, category in enumerate(CATEGORIES):
                print(f"  [{cat_idx + 1}/{len(CATEGORIES)}] {category}")

                for i in range(items_per_category):
                    trace_id = f"qa_{uuid.uuid4().hex[:8]}"
                    timestamp = datetime.now(UTC)

                    item, token_usage, error = generate_item(
                        client,
                        system_prompt=system_prompt,
                        category_context=contexts[category],
                        model=model,
                        temperature=temperature,
                        schema_retries=schema_retries,
                    )

                    items_done += 1

                    if item is not None and error is None:
                        trace = Trace(
                            trace_id=trace_id,
                            run_id=run_id,
                            category=category,
                            prompt_variant=prompt_variant,
                            model=model,
                            timestamp=timestamp,
                            item=item,
                        )
                        successful.append(trace)
                        write_data_line(data_f, trace)
                        write_log_line(log_f, trace=trace, token_usage=token_usage)
                        status = f"[ok] {trace_id}"
                    else:
                        failure = GenerationFailure(
                            trace_id=trace_id,
                            run_id=run_id,
                            category=category,
                            prompt_variant=prompt_variant,
                            model=model,
                            timestamp=timestamp,
                            error=error or "unknown error",
                        )
                        failure_count += 1
                        write_log_line(log_f, failure=failure)
                        status = f"[fail] {trace_id} — {error}"

                    # ETA based on rolling average
                    elapsed = time.monotonic() - gen_start
                    remaining = total - items_done
                    if items_done > 0 and remaining > 0:
                        eta_secs = (elapsed / items_done) * remaining
                        eta_min = eta_secs / 60
                        print(f"    {status}  (~{eta_min:.0f}m remaining)")
                    else:
                        print(f"    {status}")

                    # Rate-limit pause (skip after last item)
                    is_last = cat_idx == len(CATEGORIES) - 1 and i == items_per_category - 1
                    if not is_last:
                        time.sleep(REQUEST_DELAY)

                print()

    except KeyboardInterrupt:
        print(f"\n  Run interrupted after" f" {len(successful) + failure_count}/{total} items")

    success_count = len(successful)
    total_elapsed = time.monotonic() - gen_start
    elapsed_min = total_elapsed / 60
    print(
        f"Results: {success_count} succeeded,"
        f" {failure_count} failed out of {total}"
        f" ({elapsed_min:.1f}m)"
    )
    print(f"Output : {data_file_path}")
    print(f"Log    : {log_file_path}")

    return successful, failure_count


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1: DIY Q&A generation")
    parser.add_argument(
        "--variant",
        default="baseline_v2",
        help="Prompt variant name (must match a file in prompts/generator/)",
    )
    parser.add_argument(
        "--per-category",
        type=int,
        default=DEFAULT_ITEMS_PER_CATEGORY,
        dest="per_category",
        help="Number of items to generate per category",
    )
    args = parser.parse_args()

    if WANDB_API_KEY:
        try:
            weave.init(WEAVE_PROJECT)
        except Exception as e:
            print(f"  Weave tracing disabled: {e}")

    run_generation(variant=args.variant, items_per_category=args.per_category)


if __name__ == "__main__":
    main()
