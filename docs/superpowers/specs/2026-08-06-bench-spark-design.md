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
  `src/tools.py`, etc.). The benchmark is fully additive and disposable — all instrumentation and
  the Ulm-flowchart swap are done via monkeypatching from `bench_spark.py`.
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
CASE_GROUPS = {
    "heidelberg_test": {
        "input": Path('query_input/heidelberg_test'),
        "ground_truth": Path('query_input/heidelberg_test_ground_truth'),
        "run_ablation": True,   # also run plain_llm.py (no flowchart) for this group
        "ulm_case_ids": [],     # this group is never run against the Ulm flowchart
    },
    "lym_real": {
        "input": Path('query_input/lym_real'),
        "ground_truth": Path('query_input/lym_real_ground_truth'),
        "run_ablation": False,
        "ulm_case_ids": [],     # fill in ~5 case IDs (filename stems) to also run w/ Ulm flowchart
    },
    "leu_real": {
        "input": Path('query_input/leu_real'),
        "ground_truth": Path('query_input/leu_real_ground_truth'),
        "run_ablation": False,
        "ulm_case_ids": [],     # fill in ~5 case IDs (filename stems) to also run w/ Ulm flowchart
    },
}
# Single combined file covering multiple entities (Ulm's own flowchart document) — the same
# content is used for every ulm_case_ids case regardless of routed entity, see "Flowchart-source
# ablation" below.
ULM_FLOWCHART_FILE = Path('data/flowchart_ulm/flowchart.txt')
OUTPUT_DIR = Path('results/bench_spark')
```

## Input data layout (created by the user on Spark, not part of the repo)

```
query_input/heidelberg_test/                  10 Heidelberg test-case docx
query_input/heidelberg_test_ground_truth/     matching docx, same filename, real decision only
query_input/lym_real/                         anonymized real LYM (Lymphom) board cases
query_input/lym_real_ground_truth/            matching docx, same filename, real decision only
query_input/leu_real/                         anonymized real LEU (Leukämie) board cases
query_input/leu_real_ground_truth/            matching docx, same filename, real decision only
```

LYM and LEU are kept as separate groups (separate input dir, separate ground-truth dir, separate
output) rather than one combined "real cases" bucket, since they're different disease entities
with different flowcharts.

Ground truth is per-case optional. A case without a matching ground-truth file gets
`korrektheit = "kein_judge_urteil_moeglich"` and the review sheet shows the literal string
"kein Judge-Urteil möglich" (never left blank).

## Pipeline flow

Processing happens per group, in the order `heidelberg_test` → `lym_real` → `leu_real`.

1. **Load cases.** Cases for the current group are parsed via the existing `src.extraction` docx
   reader, so they're structured identically to production.
2. **Main run.** For each model in `DECISION_MODELS`, for each case in the group: call
   `agent.py`'s `run_agent()` in-process (full GUIDELINE/ADVANCED/MOLECULAR routing + RAG
   retrieval), producing a decision.
   - **Resumability:** skip if
     `results/bench_spark/<group>/raw/<model>/<case_id>.json` already exists.
   - **Error handling:** a failing case (including PubMed/CrossRef/OncoKB network errors from
     ADVANCED/MOLECULAR routing — see "Internet dependency" below) is logged and written to
     `results/bench_spark/<group>/raw/<model>/<case_id>_error.json` with the exception; the run
     continues with the next case rather than aborting. Re-running `bench_spark.py` later picks up
     only the missing/errored cases.
3. **Ablation run (`heidelberg_test` only, `run_ablation: True`).** Same models, same Heidelberg
   cases, additionally run through `plain_llm.py`'s no-context decision generation — baseline for
   the "mit vs. ohne Flowchart" comparison. Not run for `lym_real`/`leu_real`.
4. **Flowchart-source ablation (`lym_real`/`leu_real` only, cases listed in `ulm_case_ids`).** For
   each case ID in that group's `ulm_case_ids`, after the normal (standard-flowchart) run, run it
   again for every model with `src.tools.load_flowchart` monkeypatched to always return the full
   contents of `ULM_FLOWCHART_FILE`, regardless of the routed entity_slug — same
   monkeypatch-from-outside approach as the Ollama client instrumentation, so `src/tools.py` is
   never modified. `ULM_FLOWCHART_FILE` is one combined document covering multiple entities (not
   split per entity), so this is simpler than the standard lookup: no entity-matching, no skip
   case. Since the combined file is longer than a single-entity standard flowchart, these runs use
   noticeably more prompt tokens for the same case — not a like-for-like tokens/speed comparison
   against the standard run. Every Ulm run's `review.xlsx` row and its `report.html` data point
   carry an explicit annotation ("Ulm: kombiniertes Mehr-Entitäten-Dokument, höherer
   Prompt-Tokenverbrauch als Standard-Lauf") so the higher token count doesn't get misread as the
   model being less efficient.
5. **Instrumentation.** `ollama.Client.chat` is monkeypatched once at script startup (before
   `agent.py`/`plain_llm.py` are invoked) to transparently record model, prompt/eval token
   counts, and call duration for every LLM call, with no behavior change. `GET /api/ps` on the
   Ollama host is sampled before/after each case for the memory footprint of the currently loaded
   model.
6. **Judge pass ("Maester Truesight" = `gpt-oss:120b`).** One call per generated decision,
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
7. **Aggregate per group.** Combine that group's raw per-case JSON into one results table
   (pandas DataFrame) — LYM, LEU, and the Heidelberg test cases are never mixed into the same
   table, since they're different disease entities with different flowcharts.
8. **`review.xlsx` per group.** One row per case × model × flowchart-source (standard, plus Ulm
   for the `ulm_case_ids` cases in `lym_real`/`leu_real`; plus Plain for the Heidelberg ablation):
   case ID, short diagnosis, mode (Guideline/Plain), flowchart source (Standard/Ulm), model,
   generated decision + reasoning, Maester-Truesight grounding verdict + note, Maester-Truesight
   correctness verdict + note, real tumor board decision (if available), a
   "Kontext-Anmerkung" column (holds the Ulm token-count caveat from step 4 on Ulm rows, empty
   otherwise), and two empty columns for the human reviewer: "Korrekt? (ja/teilweise/nein)" and
   "Anmerkung". For the `ulm_case_ids` cases, the standard-flowchart and Ulm-flowchart rows sit
   next to each other so the difference is visible at a glance.
9. **`report.html` per group.** Self-contained Plotly report (JS embedded inline, works offline
   on Spark): tokens/sec per model, wall-time distribution per model, memory footprint per model,
   grounding-issue rate per model, case-count summary. For `lym_real`/`leu_real`, an additional
   chart compares Maester-Truesight grounding scores standard-vs-Ulm for the `ulm_case_ids`
   subset (only rendered if that list is non-empty).

## Output layout

```
results/bench_spark/heidelberg_test/raw/<model>/<case_id>.json
results/bench_spark/heidelberg_test/review.xlsx
results/bench_spark/heidelberg_test/report.html
results/bench_spark/lym_real/raw/<model>/<case_id>.json
results/bench_spark/lym_real/review.xlsx
results/bench_spark/lym_real/report.html
results/bench_spark/leu_real/raw/<model>/<case_id>.json
results/bench_spark/leu_real/review.xlsx
results/bench_spark/leu_real/report.html
```

## Internet dependency

Model inference itself (routing, decision, judge) runs entirely through the local Ollama server —
no internet required. However, `agent.py`'s routing can send a case to:

- **ADVANCED mode** — pulls PubMed/CrossRef synthesis, which needs internet.
- **MOLECULAR mode** — falls back to the cancerhotspots.org API for hotspot classification when
  no local COSMIC data file is present, which needs internet.
- **GUIDELINE mode** — matches only against the local flowchart data; fully offline-capable.

Since Spark's internet connection is known to drop intermittently, this matters: a case that hits
ADVANCED/MOLECULAR routing during a connectivity gap will fail. Per the error handling above, that
failure is isolated to the one case (logged, run continues) — it does not abort the batch, and a
later re-run of `bench_spark.py` retries only that case. No special retry logic beyond what
`agent.py` already has (added in the "Make analysis pipeline resilient" work) is added by the
benchmark itself.

## Smoke test mode

```bash
python bench_spark.py --smoke-test
```

Processes exactly the first case (alphabetically) from each of the three groups
(`heidelberg_test/`, `lym_real/`, `leu_real/`), only with `gpt-oss:20b`, through the full
pipeline including the judge pass, writing to a separate `results/bench_spark_smoketest/<group>/`
output directory (so it never collides with the real run's resumability cache). Prints a clear
PASS/FAIL summary per stage and per group (extraction, decision, judge, report generation). Meant
to be run once by the user on Spark to validate the whole wiring — including all three group/GT
folder paths — before committing to the multi-hour full run. The Ulm-flowchart ablation is not
exercised by the smoke test (it only runs for the specific `ulm_case_ids`, which are unlikely to
include the alphabetically-first case).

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
- `BENCH_SPARK_README.md` — step-by-step: create folders, drop in files, set up
  `data/flowchart_ulm/flowchart.txt` and `ulm_case_ids` if doing the Ulm comparison, run smoke
  test, run full benchmark (with the tmux/nohup tip), where outputs land, how to fill in
  `review.xlsx`, how to open `report.html`.
