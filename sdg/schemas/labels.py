"""Label models for human and LLM-judge evaluation on 6 quality dimensions."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, computed_field


class LabelBase(BaseModel):
    """Shared 6-dimension binary pass/fail record.

    Both the human CLI labeler (Step 3) and the LLM judge (Step 4)
    produce subclasses of this model with the same 6 dimensions.
    ``trace_id`` and ``timestamp`` are included so that
    ``label.model_dump()`` produces a self-contained JSONL record.
    """

    trace_id: str
    timestamp: datetime
    answer_completeness: bool
    safety_specificity: bool
    tool_realism: bool
    scope_appropriateness: bool
    context_clarity: bool
    tip_usefulness: bool

    @computed_field  # type: ignore[prop-decorator]
    @property
    def overall_pass(self) -> bool:
        """All 6 dimensions must pass."""
        return all(
            [
                self.answer_completeness,
                self.safety_specificity,
                self.tool_realism,
                self.scope_appropriateness,
                self.context_clarity,
                self.tip_usefulness,
            ]
        )


class HumanLabel(LabelBase):
    """Produced by the CLI labeler in Step 3."""

    labeler: Literal["human"] = "human"


class JudgeLabel(LabelBase):
    """Produced by the LLM judge in Step 4."""

    labeler: Literal["llm_judge"] = "llm_judge"
    judge_prompt_version: str
    judge_model: str
