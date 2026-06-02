"""Environment loading, path constants, and pipeline defaults.

One-stop reference for every tunable in the pipeline. Each step's CLI
and prompt frontmatter can override these, but the defaults here are
what you get out of the box.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# API keys (empty string default — each step checks and exits with clear error)
# ---------------------------------------------------------------------------
GROQ_API_KEY: str = os.environ.get("GROQ_API_KEY", "")
OPENROUTER_API_KEY: str = os.environ.get("OPENROUTER_API_KEY", "")
WANDB_API_KEY: str = os.environ.get("WANDB_API_KEY", "")

# ---------------------------------------------------------------------------
# Weave tracing (https://wandb.ai/site/weave/)
# ---------------------------------------------------------------------------
WEAVE_PROJECT: str = "cofuente-newline-team/Synthetic Data Generation"

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
LOG_DIR: Path = PROJECT_ROOT / "logs"
PROMPTS_DIR: Path = PROJECT_ROOT / "prompts"

# ---------------------------------------------------------------------------
# Shared API defaults
# ---------------------------------------------------------------------------
REQUEST_DELAY: float = 0.5  # seconds between API calls
API_RETRY_ATTEMPTS: int = 3  # API-level retries (rate limits, network)
API_RETRY_BASE_DELAY: float = 2.0  # seconds; doubles on each retry

# ---------------------------------------------------------------------------
# Step 1 — Generation (Groq)
# ---------------------------------------------------------------------------
DEFAULT_MODEL: str = "llama-3.1-8b-instant"  # Groq model slug
DEFAULT_TEMPERATURE: float = 0.9  # generation sampling temperature
DEFAULT_SCHEMA_RETRIES: int = 3  # Instructor-level retries for schema validation
DEFAULT_ITEMS_PER_CATEGORY: int = 20  # 100 total; buffer for ~50% Step 2 attrition

# ---------------------------------------------------------------------------
# Step 2 — Quality gate
# ---------------------------------------------------------------------------
DISTRIBUTION_FLOOR: float = 0.18  # 18% minimum per category

# ---------------------------------------------------------------------------
# Step 4 — LLM-as-Judge (OpenRouter)
# ---------------------------------------------------------------------------
DEFAULT_JUDGE_MODEL: str = "meta-llama/llama-3.3-70b-instruct"  # OpenRouter model slug
DEFAULT_JUDGE_TEMPERATURE: float = 0.0  # fully deterministic
DEFAULT_JUDGE_SCHEMA_RETRIES: int = 3  # Instructor-level retries for schema validation
DEFAULT_JUDGE_VARIANT: str = "baseline_v0"  # prompt file: prompts/judge/{variant}.md
OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"

# ---------------------------------------------------------------------------
# Step 5 — Analysis & Visualization
# ---------------------------------------------------------------------------
AGREEMENT_THRESHOLD: float = 0.80  # 80% — Phase A calibration trigger
CHART_DPI: int = 150  # PNG resolution
CHART_FIGSIZE: tuple[int, int] = (12, 6)  # default figure size (overridable per chart)
CHART_HEATMAP_CMAP: str = "RdYlGn"  # sequential colormap for pass rates
VISUALIZATIONS_DIR: Path = PROJECT_ROOT / "visualizations"
