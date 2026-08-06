# Spark Model Benchmark — Design

## Purpose

Benchmark the Ollama models available on the "Spark" machine against real (anonymized) LYM/LEU
tumor board cases and 10 Heidelberg test cases, running the actual HemaGuide production pipeline,
to justify whether Spark gets acquired as hardware. Measures speed, token consumption, and memory
footprint automatically; flags grounding/hallucination and gives a correctness pre-assessment via
an LLM judge; produces a structured sheet for human (hematologist) correctness review and an
interactive HTML report.

Final correctness judgment against real tumor board decisions is made by a human — the judge's
correctness verdict is a starting point to speed up that review, not a replacement for it.

## Branch

`bench-spark-models`, branched off `extract-openai-support`.

## Non-goals / constraints

- No changes to production code (`agent.py`, `plain_llm.py`, `src/decision.py`, `src/llm.py`,
  etc.). The benchmark is fully additive and disposable.
- No automated ground truth for correctness — that stays a human judgment call, informed by the
  judge's pre-assessment.
- Not a CI-style test suite; this is a one-off analysis tool run manually on Spark.

## Models

```python
DECISION_MODELS = [
    "gpt-oss:20b", "qwen3.6:35b-a3b", "gemma4:26b-a4b-it-qat",
    "medgemma:27b", "gpt-oss:120b",
]
JUDGE_MODEL = "gpt-oss:120b"
JUDGE_DISPLAY_NAME = "Maester Truesight"   # cosmetic name used in review.xlsx / report.html
```

## File layout

New script `bench_spark.py` at repo root (separate from the existing, smaller-scoped
`bench_models.py`, which is untouched). Path constants at the top of the file, meant to be
filled in / adjusted by the user:

```python
HEIDELBERG_TEST_DIR = Path('query_input/heidelberg_test')
HEIDELBERG_GT_DIR   = Path('query_input/heidelberg_test_ground_truth')
LYM_LEU_REAL_DIR     = Path('query_input/lym_leu_real')
LYM_LEU_GT_DIR        = Path('query_input/lym_leu_real_ground_truth')
OUTPUT_DIR           = Path('results/bench_spark')
```

## Input data layout (created by the user on Spark, not part of the repo)

```
query_input/heidelberg_test/                  10 Heidelberg test-case docx
query_input/heidelberg_test_ground_truth/     matching docx, same filename, real decision only
query_input/lym_leu_real/                     anonymized real LYM/LEU cases
query_input/lym_leu_real_ground_truth/        matching docx, same filename, real decision only
```

Ground truth is per-case optional. A case without a matching ground-truth file gets
`korrektheit = "kein_judge_urteil_moeglich"` and the review sheet shows the literal string
"kein Judge-Urteil möglich" (never left blank).

## Pipeline flow

1. **Load cases.** Heidelberg cases first, then real cases — parsed via the existing
   `src.extraction` docx reader, so cases are structured identically to production.
2. **Main run.** For each model in `DECISION_MODELS`, for each case (Heidelberg then real): call
   `agent.py`'s `run_agent()` in-process (full GUIDELINE/ADVANCED/MOLECULAR routing + RAG
   retrieval), producing a decision.
   - **Resumability:** skip if `results/bench_spark/raw/<model>/<case_id>.json` already exists.
   - **Error handling:** a failing case is logged and written to
     `results/bench_spark/raw/<model>/<case_id>_error.json` with the exception; the run continues
     with the next case rather than aborting.
3. **Ablation run (Heidelberg only).** Same models, same Heidelberg cases, additionally run
   through `plain_llm.py`'s no-context decision generation — baseline for the "mit vs. ohne
   Flowchart" comparison.
4. **Instrumentation.** `ollama.Client.chat` is monkeypatched once at script startup (before
   `agent.py`/`plain_llm.py` are invoked) to transparently record model, prompt/eval token
   counts, and call duration for every LLM call, with no behavior change. `GET /api/ps` on the
   Ollama host is sampled before/after each case for the memory footprint of the currently loaded
   model.
5. **Judge pass ("Maester Truesight" = `gpt-oss:120b`).** One call per generated decision,
   receiving: the decision text, the context that was actually fed to the decision model
   (flowchart/retrieval chunks, or "none" for plain runs), and the ground-truth decision text if
   available. Structured JSON output:
   ```json
   {
     "grounding": "grounded|teilweise|nicht_grounded",
     "grounding_notiz": "...",
     "korrektheit": "stimmt_ueberein|teilweise|weicht_ab|kein_judge_urteil_moeglich",
     "korrektheit_notiz": "..."
   }
   ```
6. **Aggregate.** Combine all raw per-case JSON into one results table (pandas DataFrame).
7. **`review.xlsx`.** One row per case × model (× mode, for the Heidelberg plain/guideline
   pair): case ID, short diagnosis, mode (Guideline/Plain), model, generated decision +
   reasoning, Maester-Truesight grounding verdict + note, Maester-Truesight correctness verdict +
   note, real tumor board decision (if available), and two empty columns for the human reviewer:
   "Korrekt? (ja/teilweise/nein)" and "Anmerkung".
8. **`report.html`.** Self-contained Plotly report (JS embedded inline, works offline on Spark):
   tokens/sec per model, wall-time distribution per model, memory footprint per model,
   grounding-issue rate per model, case-count summary.

## Smoke test mode

```bash
python bench_spark.py --smoke-test
```

Processes exactly the first case (alphabetically) from `heidelberg_test/` and from
`lym_leu_real/`, only with `gpt-oss:20b`, through the full pipeline including the judge pass,
writing to a separate `results/bench_spark_smoketest/` output directory (so it never collides
with the real run's resumability cache). Prints a clear PASS/FAIL summary per stage (extraction,
decision, judge, report generation). Meant to be run once by the user on Spark to validate the
whole wiring before committing to the multi-hour full run.

## Full run

```bash
python bench_spark.py
```

Processes everything; resumable; can take hours, especially for `gpt-oss:120b`. Since Spark is
accessed over SSH (see prior debugging in this project), the README recommends running this
inside `tmux`/`screen` or with `nohup` so a dropped SSH connection doesn't kill the run.

## Testing

No formal unit test suite — this is a one-off analysis tool. The `--smoke-test` mode is the
validation gate: it must pass end-to-end before the full run is started.

## Deliverables

- `bench_spark.py`
- `BENCH_SPARK_README.md` — step-by-step: create folders, drop in files, run smoke test, run full
  benchmark (with the tmux/nohup tip), where outputs land, how to fill in `review.xlsx`, how to
  open `report.html`.
