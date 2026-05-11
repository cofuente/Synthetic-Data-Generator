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

Create your `.env` at the repo root with two required keys:

```
GROQ_API_KEY=...        # required — generator
OPENROUTER_API_KEY=...  # required — judge + dedup embeddings
HF_TOKEN=...            # optional — can be used to source dataset `dipenbhuva/home-diy-repair-qa`
```

Lock it down:

```bash
chmod 600 .env
```

The file is gitignored. Loaded into Python via `python-dotenv`'s `load_dotenv()`.

### Daily use

```bash
conda activate sdg
jupyter lab    # or run a pipeline script directly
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

## Architecture (high level)

Six-step pipeline (full details in `ProjectInstructions.md`):

1. **Generation** — Groq LLM produces structured Q&A items (Pydantic + Instructor)
2. **Quality gate** — schema validation, per-dimension heuristic pre-checks, deduplication, category-distribution check vs. the Hugging Face benchmark
3. **Human labeling** — CLI walks a reviewer through each item across six quality dimensions
4. **LLM-as-Judge** — independent OpenRouter-served judge scores the same six dimensions
5. **Analysis & visualization** — segment-level metrics + heatmap + agreement charts
6. **Iteration** — Phase A calibrates the judge to ≥80% human agreement, then Phase B corrects the generation prompt for the worst segment × worst dimension and re-runs
