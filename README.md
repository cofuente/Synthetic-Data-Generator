# Synthetic Data Generator

An automated pipeline that generates synthetic Q&A data for a Home DIY repair assistant, runs data-quality checks, labels each item across six quality dimensions using both human review and an LLM-as-Judge, and iteratively improves the generation prompt by retracing poorly performing segments. Mirrors a real-world MLOps generate → evaluate → diagnose → fix workflow.

Full project specification: [`ProjectInstructions.md`](./ProjectInstructions.md).

## Quickstart

This project uses **Anaconda** at `~/anaconda3` and a **single conda environment** named `sdg`, fully described by `environment.yml`. No torch — the pipeline is pure API-call.

### First-time setup

```bash
conda env create -f environment.yml
conda activate sdg
python -m ipykernel install --user --name sdg --display-name "Python (SDG)"
pre-commit install
```

### Secrets

Create your `.env` at the repo root:

```
GROQ_API_KEY=...        # required — generator (Step 1)
OPENROUTER_API_KEY=...  # required — judge + dedup embeddings (Steps 2, 4)
WANDB_API_KEY=...       # required — Weave tracing (all steps)
HF_TOKEN=...            # optional — can be used to source dataset dipenbhuva/home-diy-repair-qa
```

Lock it down:

```bash
chmod 600 .env
```

The file is gitignored. Loaded into Python via `python-dotenv`'s `load_dotenv()`.

### Daily use

```bash
conda activate sdg
python -m sdg.generator --variant baseline_v1                     # Step 1: generate (12/category = 60 items)
python -m sdg.generator --per-category 3                          # Step 1: quick smoke test (15 items)
python -m sdg.quality_gate                                        # Step 2: quality gate (exits non-zero if gate fails)
python -m sdg.quality_gate --input data/generated/x.jsonl         # explicit input
python -m sdg.quality_gate --dry-run                              # check only, no output
python -m sdg.human_labeler                                       # Step 3: label passed items (auto-discover)
python -m sdg.human_labeler --sample 20                           # Step 3: label 20 items (stratified)
python -m sdg.human_labeler --dry-run                             # Step 3: preview display, no writes
python scripts/inspect_generated.py                               # print the most recent Step 1 output
jupyter lab                                                       # optional: notebooks
```

### Adding a package

```bash
conda activate sdg
pip install <pkg>
```

Then pin the line in `environment.yml`'s `pip:` block. Get the exact installed version with `pip show <pkg> | grep -i version`.

### Rebuilding from scratch

```bash
conda env create -f environment.yml
conda activate sdg
python -m ipykernel install --user --name sdg --display-name "Python (SDG)"
pre-commit install
```

## Repo Structure

```
sdg/                    Python package — pipeline modules
  config.py             env loading, paths, generation defaults
  generator.py          Step 1 — Groq + Instructor generation loop
  quality_gate.py       Step 2 — per-item checks, dedup, distribution gate
  human_labeler.py      Step 3 — CLI for human 6-dim pass/fail labeling
  prompt_loader.py      YAML frontmatter parser, category context loader
  schemas/              Pydantic models shared across all steps
    qa.py               Category type, QAItem (7-field content model)
    labels.py           LabelBase, HumanLabel, JudgeLabel (6-dim pass/fail)
    trace.py            GateResult, GateReport, Trace (per-item record across Steps 1-4)

prompts/                Prompt templates (markdown with YAML frontmatter)
  generator/            One file per generator prompt variant
  category_context/     One file per repair category (5 total)

scripts/                Standalone utility scripts
tests/                  pytest test suite mirroring sdg/ structure
data/                   Pipeline output (gitignored except curated samples)
logs/                   Per-step JSONL logs (gitignored)
notebooks/              Jupyter notebooks for exploration (to be added as needed)
```

### Output conventions

| Artifact | Path |
|---|---|
| Step 1 data | `data/generated/{variant}_run_{YYYYMMDD}_{HHMMSS}_{4hex}.jsonl` |
| Step 2 gated data | same stem + `_gated.jsonl` — contains **all** traces (passed and failed), each with `gate_result` populated; downstream steps filter on `gate_result.passed` |
| Step 1 log | `logs/step1_{variant}_{run_id}.jsonl` |
| Step 2 report | `logs/step2_{variant}_{run_id}.json` |
| Step 3 human labels | `data/labels/human_{stem}.jsonl` |
| Step 3 session log | `logs/step3_{variant}_{run_id}.json` |

### Generation defaults

Defined in `sdg/config.py`; overridable via CLI flags or prompt frontmatter.

| Setting | Default | Source |
|---|---|---|
| Model | `llama-3.3-70b-versatile` | `DEFAULT_MODEL` |
| Items per category | 12 (60 total per run) | `DEFAULT_ITEMS_PER_CATEGORY` |
| Inter-call delay | 0.5 s | `REQUEST_DELAY` |
| API retry attempts | 3 (exponential backoff with jitter) | `API_RETRY_ATTEMPTS`, `API_RETRY_BASE_DELAY` |
| Distribution floor (Step 2) | 0.18 (18% per category) | `DISTRIBUTION_FLOOR` |
| Weave project | `cofuente-newline-team/Synthetic Data Generation` | `WEAVE_PROJECT` |

## Architecture (high level)

> **Current status (branch `step-3`)**: Steps 1 and 2 are implemented and tested (82 tests, all passing). Steps 3–6 are not yet built. The most recent baseline run produced 60 items, of which only 20 cleared the Step 2 gate (mostly D2 `safety_info_too_short` plus 16 dedup removals). Two categories fell well below the 18% distribution floor (`general_home_repair`: 2, `appliance_repair`: 3), so the gate reports `gate_pass: false`. **The baseline is being regenerated before Step 3 begins** so labeling runs against a batch that actually clears the distribution check.

Six-step pipeline (full details in `ProjectInstructions.md`):

1. **Generation** — Groq LLM produces structured Q&A items (Pydantic + Instructor)
2. **Quality gate** — per-item: Pydantic re-validation + 6 concrete heuristic checks (`AnswerLengthCheck` D1, `SafetyLengthCheck` D2, `GenericSafetyPhraseCheck` D2, `ToolRealismCheck` D3, `TipLengthCheck` D6, `GenericTipPhraseCheck` D6); D4 and D5 are saved for the LLM judge. Batch: two dedup strategies (`FuzzyMatchDedup` via rapidfuzz `token_sort_ratio` at threshold 85; `CategoryQuestionTypeDedup` capping each category × question-type bucket at 3), then a per-category distribution check (≥ 18%, benchmark-aligned). Exits non-zero on gate failure.
3. **Human labeling** — CLI walks a reviewer through each item across six quality dimensions
4. **LLM-as-Judge** — independent OpenRouter-served judge scores the same six dimensions
5. **Analysis & visualization** — segment-level metrics + heatmap + agreement charts
6. **Iteration** — Phase A calibrates the judge to ≥80% human agreement, then Phase B corrects the generation prompt for the worst segment × worst dimension and re-runs

## Tracing

Pipeline runs are traced with [W&B Weave](https://wandb.ai/site/weave/), which auto-instruments Groq and Instructor calls. Each pipeline run produces a nested trace tree visible in the Weave dashboard showing:

- **LLM calls** — model, input messages, structured Pydantic output, token counts, latency
- **Pipeline functions** — `run_generation`, `generate_item`, and future step functions decorated with `@weave.op`

Tracing activates automatically when `WANDB_API_KEY` is set in `.env`. If the key is absent, the pipeline runs normally without tracing. Traces are viewable at `wandb.ai/cofuente-newline-team/Synthetic Data Generation` under the Weave > Traces tab.

**Planned: Classic W&B experiment tracking (Step 6).** Weave provides per-call LLM tracing for debugging. For run-over-run aggregate metrics (pass rates, failure counts, improvement ratios across iterations), classic `wandb.init()` / `wandb.log()` will be added in Step 6. This produces local `.wandb` files viewable in-IDE via the [Bread Wandb Viewer](https://marketplace.visualstudio.com/items?itemName=bread-tech.wandb-viewer) extension and run-comparison charts in the W&B web dashboard.

## Code Quality

Pre-commit hooks run automatically on every `git commit`. If a hook fails, the commit is blocked until the issue is fixed. Configuration lives in `.pre-commit-config.yaml` and `pyproject.toml`.

### Formatters and linters

| Tool | What it does | Config |
|------|-------------|--------|
| [**Black**](https://black.readthedocs.io/) | Auto-formats Python code (opinionated, deterministic) | `pyproject.toml` `[tool.black]` |
| [**Ruff**](https://docs.astral.sh/ruff/) | Fast Python linter + import sorter | `pyproject.toml` `[tool.ruff]` |
| [**mypy**](https://mypy.readthedocs.io/) | Static type checker (strict mode) | `pyproject.toml` `[tool.mypy]` |

### Key conventions enforced by Ruff

Ruff is configured to enforce these [rule sets](https://docs.astral.sh/ruff/rules/):

- **E / W** — pycodestyle errors and warnings, including **E501: line length ≤ 100 characters**
- **F** — pyflakes (unused imports, undefined names)
- **I** — isort-compatible import ordering
- **N** — PEP 8 naming conventions
- **UP** — pyupgrade (use modern Python syntax)
- **B** — flake8-bugbear (common pitfalls)
- **SIM** — flake8-simplify (simplifiable code patterns)

The `--fix` flag in the pre-commit hook auto-fixes what it can (e.g., import sorting, unused imports). Issues like line-too-long (E501) require a manual fix — Ruff won't break your lines for you.

### Other pre-commit hooks

| Hook | What it does |
|---|---|
| [**gitleaks**](https://github.com/gitleaks/gitleaks) | Scans staged changes for committed secrets (API keys, tokens); blocks the commit on any match |
| **check-added-large-files** | Rejects any staged file > 1024 KB |
| **trailing-whitespace**, **end-of-file-fixer** | File hygiene |
| **check-yaml**, **check-toml** | Parse-checks YAML/TOML config files |
| **check-merge-conflict** | Blocks commits containing unresolved merge markers |

### Running checks manually

```bash
black sdg/ tests/ scripts/       # auto-format
ruff check sdg/ tests/ scripts/  # lint (add --fix to auto-fix)
mypy sdg/ tests/                 # type-check
pytest tests/ -v                 # test suite
```
