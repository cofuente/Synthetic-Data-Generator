"""Environment loading, path constants, and generation defaults."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# API keys (empty string default — generator checks and exits with clear error)
GROQ_API_KEY: str = os.environ.get("GROQ_API_KEY", "")
OPENROUTER_API_KEY: str = os.environ.get("OPENROUTER_API_KEY", "")
WANDB_API_KEY: str = os.environ.get("WANDB_API_KEY", "")

# Weave tracing project name (https://wandb.ai/site/weave/)
WEAVE_PROJECT: str = "cofuente-newline-team/Synthetic Data Generation"

# Paths
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
LOG_DIR: Path = PROJECT_ROOT / "logs"
PROMPTS_DIR: Path = PROJECT_ROOT / "prompts"

# Generation defaults (overridable via CLI args or prompt frontmatter)
DEFAULT_MODEL: str = "llama-3.3-70b-versatile"
DEFAULT_ITEMS_PER_CATEGORY: int = 12  # 60 total; buffer for Step 2 filtering
REQUEST_DELAY: float = 0.5  # seconds between API calls
API_RETRY_ATTEMPTS: int = 3  # API-level retries (rate limits, network)
API_RETRY_BASE_DELAY: float = 2.0  # seconds; doubles on each retry

# Quality gate defaults
DISTRIBUTION_FLOOR: float = 0.18  # 18% minimum per category
