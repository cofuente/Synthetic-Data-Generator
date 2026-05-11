"""Gate result and per-item trace record assembled across Steps 1-4."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel

from sdg.schemas.labels import HumanLabel, JudgeLabel
from sdg.schemas.qa import Category, QAItem


class GateResult(BaseModel):
    """Step 2 quality gate outcome for a single item.

    ``checks_failed`` entries use the dimension-prefixed convention:
    ``"D2:safety_info_too_short"``, ``"D6:tips_generic_phrase"``.
    This lets Step 5 analysis map gate failures to dimensions.
    """

    passed: bool
    schema_valid: bool
    checks_failed: list[str] = []
    dropped_reason: str | None = None


class Trace(BaseModel):
    """Per-item record assembled across Steps 1-4.

    Step 1 fields are required (a Trace always starts from generation).
    Steps 2-4 are optional sub-models — check pipeline progress with
    ``trace.gate_result is not None``, etc.
    """

    # Step 1 — Generation (required)
    trace_id: str
    run_id: str
    category: Category
    prompt_variant: str
    model: str
    timestamp: datetime
    item: QAItem

    # Step 2 — Quality gate
    gate_result: GateResult | None = None

    # Step 3 — Human label
    human_label: HumanLabel | None = None

    # Step 4 — LLM judge label
    judge_label: JudgeLabel | None = None
