# AutoDS Agent

An agent that turns a messy CSV and a goal in plain English into a validated ML model, a report and a
reproducible notebook. LLM-written code runs in a locked-down Docker sandbox; every number in the
results comes from running code, never from the LLM.

**Status:** Week 1 (setup, sandbox, profiler, LLM router). Agent loop arrives in Weeks 2 to 4.

## Quick start (Windows PowerShell, venv active)

```
pip install -r requirements.txt
docker build -t autods-sandbox:latest sandbox      # first time only, takes a few minutes
python scripts/cli.py sandbox-test                 # should end with: SANDBOX CHECK: PASSED
python -m pytest -q                                # Docker tests run automatically when Docker + image exist
python scripts/cli.py llm-models                   # pools and today's usage
python scripts/cli.py llm-test --tier workhorse    # one tiny request (uses 1 quota unit)
python scripts/cli.py profile data/yourfile.csv --target churn
```

## Layout

| Folder | What it holds |
|---|---|
| `agent/` | `llm.py`: tiered model router, rate limits, daily quota, cache, replay mode |
| `sandbox/` | Dockerfile and `runner.py` (the locked-down code runner) |
| `tools/` | `profile_dataset.py`: deterministic data profiler (no LLM inside) |
| `configs/` | `models.yaml`: free-tier limits and model IDs |
| `scripts/` | `cli.py` |
| `tests/` | unit tests (Docker tests are skipped when Docker is not available) |

## Free-tier notes

* Limits live in `configs/models.yaml` (copied from AI Studio on 2026-12-12). Re-check before big runs.
* Verify each model ID in AI Studio. A wrong ID is skipped automatically, but that model is then unused.
* `AUTODS_LLM_MODE=replay` answers only from `.cache/` (free tests, no API calls).
* Use public datasets only: free-tier prompts may be used by Google to improve its products.
