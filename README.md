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
python -m sdg.generator --variant baseline_v3                     # Step 1: generate (30/category = 150 items)
python -m sdg.generator --per-category 3                          # Step 1: quick smoke test (15 items)
python -m sdg.quality_gate                                        # Step 2: quality gate (exits non-zero if gate fails)
python -m sdg.quality_gate --input data/generated/x.jsonl         # explicit input
python -m sdg.quality_gate --dry-run                              # check only, no output
python -m sdg.human_labeler                                       # Step 3: label passed items (auto-discover)
python -m sdg.human_labeler --sample 20                           # Step 3: label 20 items (stratified)
python -m sdg.human_labeler --dry-run                             # Step 3: preview display, no writes
python -m sdg.llm_judge                                           # Step 4: judge gated items (auto-discover)
python -m sdg.llm_judge --variant baseline_v0 --force             # Step 4: re-judge all items
python -m sdg.llm_judge --dry-run                                 # Step 4: preview without API calls
python -m sdg.analysis                                            # Step 5: metrics + charts (auto-discover)
python -m sdg.analysis --dry-run                                  # Step 5: preview label file status
python -m sdg.analysis --compare logs/step5_a.json logs/step5_b.json  # Step 5: compare two runs
python -m sdg.iteration phase-a                                   # Step 6: judge calibration check
python -m sdg.iteration phase-b --baseline logs/step5_base.json   # Step 6: diagnostic (worst segment)
python -m sdg.iteration phase-b --baseline logs/step5_base.json \
  --corrected logs/step5_fix.json                                 # Step 6: before/after comparison
python -m sdg.iteration status                                    # Step 6: print iteration log summary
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
  llm_judge.py          Step 4 — OpenRouter LLM-as-Judge scoring
  analysis.py           Step 5 — segment metrics, agreement, gate stats
  visualizations.py     Step 5 — chart rendering (heatmap, agreement, comparison)
  iteration.py          Step 6 — Phase A calibration + Phase B correction
  prompt_loader.py      YAML frontmatter parser, category context loader
  schemas/              Pydantic models shared across all steps
    qa.py               Category type, QAItem (7-field content model)
    labels.py           LabelBase, HumanLabel, JudgeLabel (6-dim pass/fail)
    trace.py            GateResult, GateReport, Trace (per-item record across all steps)

prompts/                Prompt templates (markdown with YAML frontmatter)
  generator/            One file per generator prompt variant
  judge/                One file per judge prompt variant
  category_context/     One file per repair category (5 total)

scripts/                Standalone utility scripts
  inspect_generated.py  Pretty-print the most recent Step 1 JSONL (question, counts, answer length per item)
  patch_variant.py      Use to rename a run's variant in filenames + JSONL records for the occasional misfire
tests/                  pytest test suite mirroring sdg/ structure
data/                   Pipeline output (`generated/` and `raw/` gitignored; `labels/` and `benchmark_cache/` tracked)
logs/                   Per-step JSONL logs + iteration logs (gitignored)
visualizations/         Step 5 chart PNGs (gitignored)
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
| Step 4 judge labels | `data/labels/judge_{judge_variant}_{stem}.jsonl` |
| Step 4 log | `logs/step4_{judge_variant}_{run_id}.jsonl` |
| Step 5 metrics | `logs/step5_{variant}_{run_id}.json` |
| Step 5 charts | `visualizations/{variant}_segment_heatmap.png`, `*_agreement.png`, `*_category_distribution.png` |
| Step 5 comparison charts | `visualizations/{variant}_pass_rate_comparison.png`, `*_improvement_summary.png` |
| Step 6 iteration log (md) | `logs/iterations.md` |
| Step 6 iteration log (json) | `logs/iterations.json` |

### Generation defaults

Defined in `sdg/config.py` — the single source of truth for all tunables. Prompt frontmatter documents the values a prompt was authored against but does not override config.

| Setting | Default | Source |
|---|---|---|
| Generator model | `llama-3.1-8b-instant` (Groq) | `DEFAULT_MODEL` |
| Items per category | 30 (150 total per run) | `DEFAULT_ITEMS_PER_CATEGORY` |
| Inter-call delay | 0.5 s | `REQUEST_DELAY` |
| API retry attempts | 3 (exponential backoff with jitter) | `API_RETRY_ATTEMPTS`, `API_RETRY_BASE_DELAY` |
| Distribution floor (Step 2) | 0.18 (18% per category) | `DISTRIBUTION_FLOOR` |
| Judge model | `meta-llama/llama-3.3-70b-instruct` (OpenRouter) | `DEFAULT_JUDGE_MODEL` |
| Judge temperature | 0.0 | `DEFAULT_JUDGE_TEMPERATURE` |
| Judge prompt variant | `baseline_v0` | `DEFAULT_JUDGE_VARIANT` |
| Agreement threshold (Step 5) | 0.80 (80%) | `AGREEMENT_THRESHOLD` |
| Weave project | `cofuente-newline-team/Synthetic Data Generation` | `WEAVE_PROJECT` |

## Architecture (high level)

> **Current status:** All 6 pipeline steps are implemented and tested (~235 tests). Steps 1–4 are merged to `main`; Steps 5–6 are on the `step-6` branch pending final pipeline run. Currently running the full pipeline with an 8B model (`llama-3.1-8b-instant`) to establish a weak baseline for the Step 6 improvement narrative.

Six-step pipeline (full details in `ProjectInstructions.md`):

1. **Generation** — Groq LLM produces structured Q&A items (Pydantic + Instructor)
2. **Quality gate** — per-item: Pydantic re-validation + 6 concrete heuristic checks (`AnswerLengthCheck` D1, `SafetyLengthCheck` D2, `GenericSafetyPhraseCheck` D2, `ToolRealismCheck` D3, `TipLengthCheck` D6, `GenericTipPhraseCheck` D6); D4 and D5 are saved for the LLM judge. Batch: two dedup strategies (`FuzzyMatchDedup` via rapidfuzz `token_sort_ratio` at threshold 85; `CategoryQuestionTypeDedup` capping each category × question-type bucket at 5), then a per-category distribution check (≥ 18%, benchmark-aligned). Exits non-zero on gate failure.
3. **Human labeling** — CLI walks a reviewer through each item across six quality dimensions
4. **LLM-as-Judge** — independent OpenRouter-served judge scores the same six dimensions
5. **Analysis & visualization** — segment-level metrics + heatmap + agreement charts
6. **Iteration** — Phase A calibrates the judge to ≥80% human agreement, then Phase B corrects the generation prompt for the worst segment × worst dimension and re-runs

## Tracing

Pipeline runs are traced with [W&B Weave](https://wandb.ai/site/weave/), which auto-instruments Groq and Instructor calls. Each pipeline run produces a nested trace tree visible in the Weave dashboard showing:

- **LLM calls** — model, input messages, structured Pydantic output, token counts, latency
- **Pipeline functions** — all step entry points (`run_generation`, `run_gate`, `run_judge`, `run_analysis`, etc.) and per-item functions decorated with `@weave.op`

Tracing activates automatically when `WANDB_API_KEY` is set in `.env`. If the key is absent, the pipeline runs normally without tracing. Traces are viewable at `wandb.ai/cofuente-newline-team/Synthetic Data Generation` under the Weave > Traces tab.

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
