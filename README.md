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
python -m sdg.generator --variant baseline_v1                     # Step 1: generate
python -m sdg.quality_gate                                        # Step 2: quality gate
python -m sdg.quality_gate --input data/generated/x.jsonl         # explicit input
python -m sdg.quality_gate --dry-run                              # check only, no output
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

## Architecture (high level)

Six-step pipeline (full details in `ProjectInstructions.md`):

1. **Generation** — Groq LLM produces structured Q&A items (Pydantic + Instructor)
2. **Quality gate** — schema validation, per-dimension heuristic pre-checks, deduplication, category-distribution check vs. the Hugging Face benchmark
3. **Human labeling** — CLI walks a reviewer through each item across six quality dimensions
4. **LLM-as-Judge** — independent OpenRouter-served judge scores the same six dimensions
5. **Analysis & visualization** — segment-level metrics + heatmap + agreement charts
6. **Iteration** — Phase A calibrates the judge to ≥80% human agreement, then Phase B corrects the generation prompt for the worst segment × worst dimension and re-runs

## Tracing

Pipeline runs are traced with [W&B Weave](https://wandb.ai/site/weave/), which auto-instruments Groq and Instructor calls. Each pipeline run produces a nested trace tree visible in the Weave dashboard showing:

- **LLM calls** — model, input messages, structured Pydantic output, token counts, latency
- **Pipeline functions** — `run_generation`, `generate_item`, and future step functions decorated with `@weave.op`

Tracing activates automatically when `WANDB_API_KEY` is set in `.env`. If the key is absent, the pipeline runs normally without tracing.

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

### Running checks manually

```bash
black sdg/ tests/ scripts/       # auto-format
ruff check sdg/ tests/ scripts/  # lint (add --fix to auto-fix)
mypy sdg/ tests/                 # type-check
pytest tests/ -v                 # test suite
```
