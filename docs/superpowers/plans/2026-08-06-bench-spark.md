# Spark Model Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `bench_spark.py`, a standalone, resumable benchmark tool that runs HemaGuide's real
production pipeline across 5 local Ollama models on Heidelberg test cases plus anonymized LYM/LEU
tumor board cases, capturing speed/token/memory metrics automatically, an LLM judge's
grounding+correctness pre-assessment, and producing a per-group `review.xlsx` (for human
correctness review) and interactive `report.html`.

**Architecture:** A `bench_spark/` package with one focused module per concern
(config, Ollama-call instrumentation via monkeypatch, Ulm-flowchart swap via monkeypatch, the
per-case/per-model pipeline runner, the judge, the review sheet, the HTML report), driven by a
thin `bench_spark.py` CLI entrypoint. Zero changes to production code — every hook into
`agent.py`/`plain_llm.py`/`src/tools.py` is a monkeypatch applied from outside those modules.

**Tech Stack:** Python (existing `HemaGuide_venv`), `pandas` + `openpyxl` for `review.xlsx`,
`plotly` for `report.html`, the project's existing `ollama`, `src.*`, `agent.py`, `plain_llm.py`.

**Reference:** Design spec at
[docs/superpowers/specs/2026-08-06-bench-spark-design.md](../specs/2026-08-06-bench-spark-design.md).

**Branch:** `bench-spark-models` (already created and checked out; the design spec is already
committed there).

---

## Important implementation facts gathered from the codebase (read this before starting)

- `agent.py`'s `run_agent(case, config)` calls `load_flowchart(entity_slug)` via its own
  **directly-imported name** (`from src.tools import ... load_flowchart` at `agent.py:22`, called
  at `agent.py:96`). Patching `src.tools.load_flowchart` alone does **not** affect this call —
  both `agent.load_flowchart` and `src.tools.load_flowchart` must be patched. (`src/tools.py:870`
  also calls `load_flowchart` internally for the same case, via its own module-global lookup,
  which **is** covered by patching `src.tools.load_flowchart`.)
- Extraction (docx → structured case dict) is a separate, cacheable step from decision generation.
  `process_query_input.process_query_documents(query_files, extraction_model, llm_mode,
  force_extract, api_key)` takes an explicit file list (not a hardcoded directory) and caches to
  `extracted_data/query_input/{stem}.json`, keyed only by filename stem — **not** by model. Run
  this once per group, not once per model.
- Per-model steps after extraction: `src.enrich_document(case, 'query_input', model=decision_model,
  llm_mode=..., api_key=...)` (caches to `enriched_data/query_input/{stem}__{model_safe}.json`,
  keyed by model — safe to call once per (case, model)), then `run_agent(enriched_case, config)`
  from `agent.py`.
- `config` dict for `run_agent`: `{'llm_mode', 'llm_api_key', 'decision_model', 'embedding_model',
  'embedding_api_key', 'n_similar_cases', 'prompt_output_dir', 'prompt_model', 'prompt_run_id'}`.
  The last three are already-existing hooks (used by `save_prompt`) — no production code needed
  for benchmark-friendly prompt file naming.
- `src.generate_plain_decision(extracted, llm_mode, llm_api_key, decision_model, temperature,
  prompts_file, prompt_output_dir)` is the importable baseline (no-context) decision function used
  by `plain_llm.py` — call this directly for the Heidelberg ablation, no need to shell out to
  `plain_llm.py`.
- All local LLM calls in this codebase go through `ollama.Client.chat` (via `src/llm.py`'s
  `create_client`), so patching `ollama.Client.chat` once at process start intercepts every call
  made by `agent.py`, `plain_llm.py`, and `src/decision.py`, regardless of call site.
- The decision call always passes `format="json"` and never passes `tools`; the routing call
  always passes `tools=TOOLS` and never `format="json"`. This is how the instrumentation layer
  tells apart a "decision" call (the one whose message content is the grounding context) from a
  "routing" call, without needing any change to `agent.py`/`decision.py`.
- Every real decision-generating call saves its full prompt via `save_prompt(case_id, prompt_name,
  ...)` with a `prompt_name` starting with `decision_` (`decision_context`/`decision_plain` from
  `src/decision.py:292`, `decision_molecular` from `src/tools.py:837`) — no other call in the
  codebase uses that prefix (routing/tailoring/reranking calls use other names). Combined with the
  deterministic `{case_id}__{model}__{prompt_name}__run_{run_id}.txt` filename
  (`src/utils.py:391-414`), this is what Task 6 uses to reliably recover the exact context text
  fed to the decision model — added after Task 2's code review found that inferring it from
  Ollama-call ordering was unreliable (see Task 6's header note).
- `query_input/`, `extracted_data/`, `enriched_data/`, and `results/` are already gitignored
  (`.gitignore`) — none of the new case subfolders or `results/bench_spark/` need extra ignore
  rules. `data/` is **not** gitignored, so `data/flowchart_ulm/` needs an explicit `.gitignore`
  entry (Task 1) to avoid accidentally committing Ulm's proprietary flowchart content.

---

### Task 1: Dependencies, package skeleton, gitignore

**Files:**
- Modify: `requirements.txt`
- Modify: `.gitignore`
- Create: `bench_spark/__init__.py`
- Create: `bench_spark/config.py`

- [ ] **Step 1: Add new dependencies to `requirements.txt`**

Append this block at the end of `requirements.txt`:

```
# Spark benchmark (bench_spark.py)
pandas>=2.2.0  # results aggregation, review.xlsx
openpyxl>=3.1.0  # .xlsx writer engine for pandas
plotly>=5.24.0  # interactive report.html charts
```

- [ ] **Step 2: Install them into the venv**

Run: `HemaGuide_venv\Scripts\python.exe -m pip install --only-binary=:all: pandas>=2.2.0 openpyxl>=3.1.0 plotly>=5.24.0`
Expected: all three install successfully (per project convention, `--only-binary` avoids
source builds; see [python-venv-environment memory] — bump versions instead of compiling if a
wheel is missing for the local Python version).

- [ ] **Step 3: Add the Ulm flowchart data dir to `.gitignore`**

Add this line under the existing "Local data, caches & run outputs" section of `.gitignore`
(after `results/`):

```
data/flowchart_ulm/
```

- [ ] **Step 4: Create the package skeleton**

`bench_spark/__init__.py`:

```python
"""Standalone benchmark harness for evaluating local Ollama models on real HemaGuide cases.

Fully additive: every hook into agent.py / plain_llm.py / src/tools.py is a monkeypatch applied
from this package, never a change to those files. See
docs/superpowers/specs/2026-08-06-bench-spark-design.md for the full design.
"""
```

- [ ] **Step 5: Create `bench_spark/config.py`**

```python
"""Central configuration for the Spark benchmark. Fill in ulm_case_ids and drop case files into
the directories listed below before running."""
from pathlib import Path

DECISION_MODELS = [
    "gpt-oss:20b",
    "qwen3.6:35b-a3b",
    "gemma4:26b-a4b-it-qat",
    "medgemma:27b",
    "gpt-oss:120b",
]

JUDGE_MODEL = "gpt-oss:120b"
JUDGE_DISPLAY_NAME = "Maester Truesight"

CASE_GROUPS = {
    "heidelberg_test": {
        "input": Path("query_input/heidelberg_test"),
        "ground_truth": Path("query_input/heidelberg_test_ground_truth"),
        "run_ablation": True,
        "ulm_case_ids": [],
    },
    "lym_real": {
        "input": Path("query_input/lym_real"),
        "ground_truth": Path("query_input/lym_real_ground_truth"),
        "run_ablation": False,
        "ulm_case_ids": [],  # fill in ~5 case IDs (filename stems, no .docx) for the Ulm comparison
    },
    "leu_real": {
        "input": Path("query_input/leu_real"),
        "ground_truth": Path("query_input/leu_real_ground_truth"),
        "run_ablation": False,
        "ulm_case_ids": [],  # fill in ~5 case IDs (filename stems, no .docx) for the Ulm comparison
    },
}

# Single combined document covering multiple entities — used verbatim for every ulm_case_ids
# case, regardless of routed entity. See README for how to prepare this file.
ULM_FLOWCHART_FILE = Path("data/flowchart_ulm/flowchart.txt")

OUTPUT_DIR = Path("results/bench_spark")
SMOKETEST_OUTPUT_DIR = Path("results/bench_spark_smoketest")
SMOKETEST_MODEL = "gpt-oss:20b"

OLLAMA_HOST = "http://localhost:11434"
LLM_MODE = "ollama-local"
LLM_API_KEY = "ollama"
EMBEDDING_MODEL = "embeddinggemma:300m"
EMBEDDING_API_KEY = "ollama"
N_SIMILAR_CASES = 3
DECISION_TEMPERATURE = 0.3

NO_JUDGE_VERDICT = "kein_judge_urteil_moeglich"
NO_JUDGE_VERDICT_TEXT = "kein Judge-Urteil möglich"
ULM_TOKEN_NOTE = (
    "Ulm: kombiniertes Mehr-Entitäten-Dokument, höherer Prompt-Tokenverbrauch als Standard-Lauf"
)
```

- [ ] **Step 6: Commit**

```bash
git add requirements.txt .gitignore bench_spark/__init__.py bench_spark/config.py
git commit -m "Add bench_spark package skeleton and dependencies"
```

---

### Task 2: Ollama call instrumentation

**Files:**
- Create: `bench_spark/instrumentation.py`

- [ ] **Step 1: Write the module**

```python
"""Captures every ollama.Client.chat() call (model, tokens, timing, messages) by monkeypatching
the client class once at process start. No production code is modified — agent.py, plain_llm.py,
and src/decision.py all go through ollama.Client.chat internally and are unaware of this patch."""
import time
from typing import NamedTuple, Optional

import ollama
import requests

_ORIGINAL_CHAT = ollama.Client.chat
_installed = False
_calls = []
_current_tag = None


class CapturedCall(NamedTuple):
    tag: tuple
    kind: str  # "routing" | "decision" | "other"
    model: str
    messages: list
    wall_seconds: float
    prompt_tokens: int
    eval_tokens: int
    eval_seconds: float


def _classify(kwargs: dict) -> str:
    if kwargs.get("format") == "json" and "tools" not in kwargs:
        return "decision"
    if "tools" in kwargs:
        return "routing"
    return "other"


def _patched_chat(self, *args, **kwargs):
    t0 = time.time()
    response = _ORIGINAL_CHAT(self, *args, **kwargs)
    wall = time.time() - t0
    _calls.append(CapturedCall(
        tag=_current_tag,
        kind=_classify(kwargs),
        model=kwargs.get("model"),
        messages=kwargs.get("messages") or [],
        wall_seconds=wall,
        prompt_tokens=response.get("prompt_eval_count") or 0,
        eval_tokens=response.get("eval_count") or 0,
        eval_seconds=(response.get("eval_duration") or 0) / 1e9,
    ))
    return response


def install():
    """Monkeypatch ollama.Client.chat. Call exactly once, before any pipeline code runs."""
    global _installed
    if _installed:
        return
    ollama.Client.chat = _patched_chat
    _installed = True


def set_tag(tag: tuple):
    """Set the (group, case_id, model, run_label) tuple attributed to subsequent chat() calls."""
    global _current_tag
    _current_tag = tag


def calls_for_tag(tag: tuple) -> list:
    return [c for c in _calls if c.tag == tag]


def last_decision_context(tag: tuple) -> Optional[str]:
    """System-message content of the last 'decision'-kind call for this tag — this is the
    flowchart/RAG context that was actually fed to the decision model, used by the judge."""
    decision_calls = [c for c in calls_for_tag(tag) if c.kind == "decision"]
    if not decision_calls:
        return None
    messages = decision_calls[-1].messages
    system_messages = [m["content"] for m in messages if m.get("role") == "system"]
    return system_messages[0] if system_messages else None


def token_totals(tag: tuple) -> dict:
    calls = calls_for_tag(tag)
    return {
        "prompt_tokens": sum(c.prompt_tokens for c in calls),
        "eval_tokens": sum(c.eval_tokens for c in calls),
        "wall_seconds": sum(c.wall_seconds for c in calls),
        "eval_seconds": sum(c.eval_seconds for c in calls),
        "tokens_per_second": (
            sum(c.eval_tokens for c in calls) / sum(c.eval_seconds for c in calls)
            if sum(c.eval_seconds for c in calls) > 0 else 0.0
        ),
    }


def sample_memory(model: str, host: str = "http://localhost:11434") -> Optional[int]:
    """Bytes of memory the given model currently occupies, per /api/ps, or None if not loaded."""
    try:
        resp = requests.get(f"{host}/api/ps", timeout=5)
        resp.raise_for_status()
    except requests.RequestException:
        return None
    for entry in resp.json().get("models", []):
        if entry.get("model") == model:
            return entry.get("size_vram") or entry.get("size")
    return None
```

- [ ] **Step 2: Verify against a real local Ollama call**

This machine already has Ollama running locally with `qwen3:8b` pulled (used elsewhere in this
project). Run this verification script:

```bash
HemaGuide_venv\Scripts\python.exe -c "
from bench_spark import instrumentation as instr
import ollama

instr.install()
instr.set_tag(('smoke', 'case1', 'qwen3:8b', 'main'))
client = ollama.Client(host='http://localhost:11434')
client.chat(model='qwen3:8b', messages=[{'role': 'system', 'content': 'ctx'}, {'role': 'user', 'content': 'Antworte nur: OK'}], format='json')
calls = instr.calls_for_tag(('smoke', 'case1', 'qwen3:8b', 'main'))
assert len(calls) == 1, calls
assert calls[0].kind == 'decision', calls[0].kind
totals = instr.token_totals(('smoke', 'case1', 'qwen3:8b', 'main'))
assert totals['eval_tokens'] > 0, totals
ctx = instr.last_decision_context(('smoke', 'case1', 'qwen3:8b', 'main'))
assert ctx == 'ctx', ctx
print('OK', totals)
"
```

Expected: prints `OK {...}` with a non-zero `eval_tokens` and `tokens_per_second`. If `ollama`
isn't reachable, start it first (`ollama serve` in another terminal) — this is a real call against
the local Ollama instance, not a mock.

- [ ] **Step 3: Commit**

```bash
git add bench_spark/instrumentation.py
git commit -m "Add Ollama call instrumentation (monkeypatch-based, no production changes)"
```

---

### Task 3: Ulm flowchart swap

**Files:**
- Create: `bench_spark/ulm_flowchart.py`

- [ ] **Step 1: Write the module**

```python
"""Temporarily swaps in Ulm's combined multi-entity flowchart document in place of the standard
per-entity lookup. Patches both call sites that resolve to the original load_flowchart function —
agent.py imported the name directly (`from src.tools import load_flowchart`), so patching
src.tools.load_flowchart alone would not affect agent.py's own call. Neither agent.py nor
src/tools.py is edited."""
from contextlib import contextmanager
from pathlib import Path

import agent
import src.tools


@contextmanager
def use_ulm_flowchart(ulm_file: Path):
    text = ulm_file.read_text(encoding="utf-8")

    def _ulm_load_flowchart(entity_slug=None):
        return text

    original_agent_fn = agent.load_flowchart
    original_tools_fn = src.tools.load_flowchart
    agent.load_flowchart = _ulm_load_flowchart
    src.tools.load_flowchart = _ulm_load_flowchart
    try:
        yield
    finally:
        agent.load_flowchart = original_agent_fn
        src.tools.load_flowchart = original_tools_fn
```

- [ ] **Step 2: Verify the swap and restore, without calling any LLM**

```bash
mkdir -p "C:\Users\veronika.stiegler\Documents\HemaGuide\results\_tmp_ulm_check"
```

```bash
HemaGuide_venv\Scripts\python.exe -c "
from pathlib import Path
import agent, src.tools
from bench_spark.ulm_flowchart import use_ulm_flowchart

tmp = Path('results/_tmp_ulm_check/flowchart.txt')
tmp.write_text('ULM TEXT', encoding='utf-8')

before_agent = agent.load_flowchart('anything')
before_tools = src.tools.load_flowchart('anything')

with use_ulm_flowchart(tmp):
    assert agent.load_flowchart('anything') == 'ULM TEXT'
    assert src.tools.load_flowchart('anything') == 'ULM TEXT'

assert agent.load_flowchart('anything') == before_agent
assert src.tools.load_flowchart('anything') == before_tools
print('OK')
"
```

Expected: prints `OK` — confirms both call sites are patched inside the context manager and both
are correctly restored afterward.

- [ ] **Step 3: Clean up the temp check dir and commit**

```bash
rm -rf "C:\Users\veronika.stiegler\Documents\HemaGuide\results\_tmp_ulm_check"
git add bench_spark/ulm_flowchart.py
git commit -m "Add Ulm-flowchart swap (monkeypatch-based, no production changes)"
```

---

### Task 4: Case extraction helper

**Files:**
- Create: `bench_spark/cases.py`

- [ ] **Step 1: Write the module**

```python
"""Loads and extracts the docx cases for one benchmark group, and reads matching ground-truth
decision text when present. Reuses process_query_input.py's importable extraction function and
src.extraction's docx reader — no production code changes."""
from pathlib import Path
from typing import Dict, List, Optional

import src
from src.extraction import read_docx
from process_query_input import process_query_documents

EXTRACTION_MODEL = "gpt-oss:20b"
EXTRACTED_CACHE_DIR = Path("extracted_data/query_input")


def extract_group_cases(input_dir: Path, llm_mode: str, api_key: str) -> List[Dict]:
    """Extract every .docx in input_dir (cached by filename stem, safe to call once per group
    even if stems repeat across groups is avoided by the caller using distinct case IDs)."""
    query_files = sorted(f for f in input_dir.glob("*.docx") if not f.name.startswith("~"))
    if not query_files:
        return []
    process_query_documents(
        query_files=query_files,
        extraction_model=EXTRACTION_MODEL,
        llm_mode=llm_mode,
        force_extract=False,
        api_key=api_key,
    )
    cases = []
    for f in query_files:
        cache_path = EXTRACTED_CACHE_DIR / f"{f.stem}.json"
        if cache_path.exists():
            cases.append(src.load_json(cache_path))
    return cases


def load_ground_truth(case_id: str, ground_truth_dir: Path) -> Optional[str]:
    """Plain decision text from ground_truth_dir/{case_id}.docx, or None if it doesn't exist."""
    gt_path = ground_truth_dir / f"{case_id}.docx"
    if not gt_path.exists():
        return None
    return read_docx(gt_path).strip()
```

- [ ] **Step 2: Verify `load_ground_truth` against a throwaway docx**

This does not need Ollama, so it can be verified on this machine. `python-docx` (already a
project dependency) can write a minimal docx for the check:

```bash
HemaGuide_venv\Scripts\python.exe -c "
from pathlib import Path
from docx import Document
from bench_spark.cases import load_ground_truth

d = Path('results/_tmp_gt_check')
d.mkdir(parents=True, exist_ok=True)
doc = Document()
doc.add_paragraph('Beschluss: R-CHOP, 6 Zyklen.')
doc.save(d / 'case1.docx')

assert load_ground_truth('case1', d) == 'Beschluss: R-CHOP, 6 Zyklen.'
assert load_ground_truth('does_not_exist', d) is None
print('OK')
"
```

Expected: prints `OK`.

- [ ] **Step 3: Clean up and commit**

```bash
rm -rf "C:\Users\veronika.stiegler\Documents\HemaGuide\results\_tmp_gt_check"
git add bench_spark/cases.py
git commit -m "Add case extraction and ground-truth loading helpers"
```

---

### Task 5: Judge ("Maester Truesight")

**Files:**
- Create: `bench_spark/judge.py`

**Note (post-review fix, already reflected in the code below):** the original prompt wording used
"gedeckt" to explain the grounding concept one line above the schema's `"grounded"` enum literal —
a self-inflicted collision a model could plausibly echo instead of the exact token. Reworded to
"belegt" and added an explicit "exact value, no synonyms" instruction.

- [ ] **Step 1: Write the module**

```python
"""Maester Truesight: an LLM judge that rates whether a generated decision is grounded in the
context it was given, and — when a real tumor board decision is available — gives a correctness
pre-assessment to speed up the human reviewer's job. Never the final word on correctness."""
import json
import re

from src.llm import create_client, extract_content
from bench_spark.config import JUDGE_MODEL, LLM_MODE, LLM_API_KEY, NO_JUDGE_VERDICT, NO_JUDGE_VERDICT_TEXT

JUDGE_SYSTEM_PROMPT = """Du bist Maester Truesight, ein strenger fachlicher Gutachter für \
haematologische Tumorboard-Entscheidungen. Du bekommst einen generierten Konferenzbeschluss, den \
Kontext, der dem entscheidenden Modell zur Verfügung stand, und optional den echten \
Tumorboard-Beschluss. Antworte NUR mit JSON in diesem Schema:
{"grounding": "grounded|teilweise|nicht_grounded", "grounding_notiz": "1-2 Sätze",
 "korrektheit": "stimmt_ueberein|teilweise|weicht_ab", "korrektheit_notiz": "1-2 Sätze"}
"grounding" bewertet, ob jede Aussage im Beschluss durch den Kontext belegt ist. "korrektheit" \
vergleicht den Beschluss mit dem echten Tumorboard-Beschluss, falls einer angegeben ist. \
Antworte ausschließlich mit einem der exakten Werte oben (z.B. "grounded"), keine Synonyme \
oder deutschen Umschreibungen als Wert."""


def _build_user_prompt(decision_text: str, context_text: str, ground_truth_text: str) -> str:
    parts = [f"=== GENERIERTER BESCHLUSS ===\n{decision_text}"]
    parts.append(f"=== KONTEXT (dem Modell gegeben) ===\n{context_text or '(kein Kontext, PLAIN-Modus)'}")
    if ground_truth_text:
        parts.append(f"=== ECHTER TUMORBOARD-BESCHLUSS ===\n{ground_truth_text}")
    return "\n\n".join(parts)


def judge_decision(decision_text: str, context_text: str, ground_truth_text: str = None) -> dict:
    """Returns {"grounding", "grounding_notiz", "korrektheit", "korrektheit_notiz"}.

    When ground_truth_text is None, no LLM call for correctness is meaningful — korrektheit is
    hardcoded to NO_JUDGE_VERDICT with the literal "kein Judge-Urteil möglich" note, and only
    grounding is judged by the LLM.
    """
    client = create_client(LLM_MODE, LLM_API_KEY)
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": _build_user_prompt(decision_text, context_text, ground_truth_text)},
    ]
    response = client.chat(model=JUDGE_MODEL, messages=messages, format="json",
                            options={"temperature": 0.0})
    content = extract_content(response)
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    verdict = json.loads(content)

    if not ground_truth_text:
        verdict["korrektheit"] = NO_JUDGE_VERDICT
        verdict["korrektheit_notiz"] = NO_JUDGE_VERDICT_TEXT

    return verdict
```

- [ ] **Step 2: Verify against the real local Ollama, with a graceful skip if the judge model isn't pulled here**

`gpt-oss:120b` is a Spark-only model; this machine won't have it. Verify the module's logic with
the locally-available `qwen3:8b` as a stand-in judge model, by passing it explicitly. **Important:**
`judge.py` does `from bench_spark.config import JUDGE_MODEL` — a direct name import, which creates
a separate binding in `judge`'s own namespace at import time. Setting
`bench_spark.config.JUDGE_MODEL` afterward does **not** affect what `judge_decision` actually uses
(same class of bug as `agent.py`'s direct import of `load_flowchart`, handled in Task 3) — override
`judge.JUDGE_MODEL` directly instead:

```bash
HemaGuide_venv\Scripts\python.exe -c "
from bench_spark import judge
judge.JUDGE_MODEL = 'qwen3:8b'  # override judge's own binding — stand-in for this local check only

result = judge.judge_decision(
    decision_text='Beschluss: R-CHOP, 6 Zyklen.',
    context_text='Flowchart: DLBCL Erstlinie -> R-CHOP x6 bei fitten Patienten.',
    ground_truth_text=None,
)
assert result['korrektheit'] == 'kein_judge_urteil_moeglich', result
assert result['korrektheit_notiz'] == 'kein Judge-Urteil möglich', result
assert result['grounding'] in ('grounded', 'teilweise', 'nicht_grounded'), result
print('OK', result)
"
```

Expected: prints `OK {...}` — confirms the missing-ground-truth path is hardcoded correctly and a
real judge call round-trips valid JSON. (On Spark, `judge.JUDGE_MODEL` will already be
`gpt-oss:120b` via `config.py` at normal import time — this override is only for local
verification and must never be committed.)

- [ ] **Step 3: Commit**

```bash
git add bench_spark/judge.py
git commit -m "Add Maester Truesight grounding + correctness judge"
```

---

### Task 6: Per-case/per-model pipeline runner

**Files:**
- Create: `bench_spark/pipeline.py`
- Modify: `bench_spark/instrumentation.py` (add `clear_tag`, see Step 0)

**Important — this task revises Task 2's original design.** Task 2's code review found that
`instr.last_decision_context(tag)` (picking "the last `format=json`, no-`tools` call for this
tag") is not reliable: several non-decision calls in `src/tools.py` (`context_tailoring`,
`treatment_reranking`, `molecular_context_tailoring`) have the exact same kwargs shape, so
correctness silently depended on call ordering rather than being guaranteed. There is a reliable
alternative already built into the codebase: every real decision call
(`src/decision.py:292`'s `save_prompt(case_id, 'decision_context'|'decision_plain', ...)` and
`src/tools.py:837`'s `save_prompt(case_id, 'decision_molecular', ...)`) writes its full
system+user prompt to a **deterministically named file**
(`results/bench_spark/{group}/prompts/{case_id}__{model_safe}__{prompt_name}__run_{run_label}.txt`,
per `save_prompt`'s documented naming in `src/utils.py:391-414`) — and all three real
prompt_name values share the `decision_` prefix, while routing/tailoring/reranking calls don't.
This task reads the context from that file instead of from `instrumentation.py`'s call log,
which remains the source for token/timing metrics only (that part of Task 2 was fine — summing
tokens across all of a case's calls, including tailoring/reranking, is the correct total cost).

- [ ] **Step 0: Fix up `bench_spark/instrumentation.py`**

Two changes to the existing file:

1. **Delete the `last_decision_context` function entirely** (the one that infers "the decision
   call" from call ordering — Task 6 replaces it with the file-based
   `_decision_context_from_prompt` below). Leaving it in place would be worse than removing it:
   its docstring claims it reliably returns "the flowchart/RAG context that was actually fed to
   the decision model", which Task 2's code review found is not guaranteed — keeping a
   correctly-named, confidently-documented, but unreliable function around is a trap for whoever
   calls it next.

2. **Append this function** (after `sample_memory`):

```python
def clear_tag(tag: tuple):
    """Drop captured calls for this tag. Call after a case's metrics have been read and
    persisted, so _calls doesn't grow unbounded across a multi-hour, many-case run (each capture
    includes full message text, e.g. flowchart content, not just token counts)."""
    global _calls
    _calls = [c for c in _calls if c.tag != tag]
```

**Note (post-review revision — this is now the second revision of Task 6):** the code quality
review of the first `pipeline.py` commit (`5774d0b`) found four real issues, fixed in the version
below:

1. `run_case`'s docstring promised a distinct `..._error.json` marker file, but the code wrote
   success and failure to the *same* filename — meaning `already_done` (which only checks file
   existence) treated a transient failure as permanently done, and it would never be retried on a
   resumed run. Fixed with a separate `_error_path`; `already_done` only checks the success path,
   so a failed case is automatically retried on the next invocation, matching the whole point of
   building resumability into a multi-hour unattended run.
2. `_decision_context_from_prompt` could pick up a stale prompt file left over from an earlier,
   interrupted attempt at the same case/model/run_label (e.g. process killed after
   `agent.run_agent` wrote a decision prompt but before the record was persisted), silently
   pairing the wrong context with this run's decision. Fixed by deleting any pre-existing
   `decision_*` files for this exact (case_id, model, run_label) before each attempt.
3. `run_plain_case` called `src.enrich_document` and used the default prompts file — but
   `plain_llm.py`'s real baseline (what the design doc says this ablation should reproduce) skips
   enrichment entirely and uses a dedicated `PLAIN_BASELINE_PROMPTS` file
   (`prompts/decision_plain_baseline.yaml`). Without this fix, the "Plain" arm of the "mit vs.
   ohne Flowchart" comparison wasn't actually comparable to production's real plain baseline.
   Fixed by calling `src.generate_plain_decision` the same way `plain_llm.py` itself does: no
   enrichment, `prompts_file=PLAIN_BASELINE_PROMPTS`.
4. `prompt_output_dir` was hardcoded to the production path (`bench_spark/{group}/prompts`)
   regardless of whether a `--smoke-test` run was in progress, so a smoke test could write into
   (and pollute) the production run's saved-prompt archive. Fixed by deriving the prompt
   directory from the `output_dir` parameter already passed in (which differs between production
   and `--smoke-test` runs), instead of hardcoding it.

- [ ] **Step 1: Write `bench_spark/pipeline.py`**

```python
"""Drives the real HemaGuide pipeline (extraction already done by cases.py, then enrichment +
run_agent, or the plain-baseline path) for one (case, model) pair, with resumability and
per-case error isolation. Writes one raw JSON file per case per model per run_label."""
import traceback
from pathlib import Path
from typing import Dict, Optional

import src
import agent
from bench_spark import instrumentation as instr
from bench_spark.config import (
    LLM_MODE, LLM_API_KEY, EMBEDDING_MODEL, EMBEDDING_API_KEY, N_SIMILAR_CASES,
    DECISION_TEMPERATURE,
)
from plain_llm import PLAIN_BASELINE_PROMPTS
from src.utils import sanitize_model_name


def _raw_path(output_dir: Path, model: str, case_id: str, run_label: str) -> Path:
    model_safe = sanitize_model_name(model)
    return output_dir / "raw" / model_safe / f"{case_id}__{run_label}.json"


def _error_path(output_dir: Path, model: str, case_id: str, run_label: str) -> Path:
    model_safe = sanitize_model_name(model)
    return output_dir / "raw" / model_safe / f"{case_id}__{run_label}_error.json"


def already_done(output_dir: Path, model: str, case_id: str, run_label: str) -> bool:
    """True only for a *successful* prior run — a failed attempt (see _error_path) is always
    retried on the next invocation rather than being permanently skipped."""
    return _raw_path(output_dir, model, case_id, run_label).exists()


def _prompt_output_dir(output_dir: Path) -> str:
    """Subpath under results/ that save_prompt writes to, derived from output_dir so a
    --smoke-test run (results/bench_spark_smoketest/...) never writes into the production run's
    prompt archive (results/bench_spark/...)."""
    return str((output_dir / "prompts").relative_to("results"))


def _prompt_dir(output_dir: Path) -> Path:
    return output_dir / "prompts"


def _clear_stale_decision_prompts(output_dir: Path, model: str, case_id: str, run_label: str):
    """Removes any decision_* prompt file left over from a previous, interrupted attempt for this
    exact case/model/run_label, so _decision_context_from_prompt can never pick up a stale file
    from a run that crashed after generating a decision but before this record was persisted."""
    model_safe = sanitize_model_name(model)
    pattern = f"{case_id}__{model_safe}__decision_*__run_{run_label}.txt"
    for f in _prompt_dir(output_dir).glob(pattern):
        f.unlink()


def _agent_config(model: str, output_dir: Path, run_label: str) -> Dict:
    return {
        "llm_mode": LLM_MODE,
        "llm_api_key": LLM_API_KEY,
        "decision_model": model,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_api_key": EMBEDDING_API_KEY,
        "n_similar_cases": N_SIMILAR_CASES,
        "prompt_output_dir": _prompt_output_dir(output_dir),
        "prompt_model": model,
        "prompt_run_id": run_label,
    }


def _decision_context_from_prompt(output_dir: Path, case_id: str, model: str, run_label: str) -> Optional[str]:
    """Reads the system-prompt content (the flowchart/RAG context actually given to the decision
    model) from the saved prompt file, matched by the deterministic `decision_*` prompt_name
    prefix — see the Task 6 header note for why this replaces call-order inference.
    _clear_stale_decision_prompts already removed any leftover file before this attempt ran, so
    at most one match is expected."""
    model_safe = sanitize_model_name(model)
    pattern = f"{case_id}__{model_safe}__decision_*__run_{run_label}.txt"
    matches = sorted(_prompt_dir(output_dir).glob(pattern))
    if not matches:
        return None
    text = matches[-1].read_text(encoding="utf-8")
    if "=== SYSTEM ===\n" not in text or "\n\n=== USER ===" not in text:
        return None
    system_part = text.split("=== SYSTEM ===\n", 1)[1]
    return system_part.split("\n\n=== USER ===")[0]


def run_case(
    case: Dict, model: str, group: str, output_dir: Path, run_label: str = "main",
) -> Optional[Dict]:
    """Runs the full production pipeline (enrich + route + decide) for one case × model.

    Skips (returns None) if already_done() (a prior *successful* run exists). On failure, writes
    a `..._error.json` marker so the next invocation of the whole script retries this case
    (already_done only checks the success path — see its docstring). run_label distinguishes
    concurrent "modes" for the same case (e.g. "main" vs "ulm") in the raw-file name.
    """
    case_id = Path(case.get("source_file", "unknown")).stem
    if already_done(output_dir, model, case_id, run_label):
        return None

    tag = (group, case_id, model, run_label)
    instr.set_tag(tag)
    _clear_stale_decision_prompts(output_dir, model, case_id, run_label)

    try:
        enriched = src.enrich_document(case, "query_input", model=model, llm_mode=LLM_MODE,
                                        api_key=LLM_API_KEY)
        decision = agent.run_agent(enriched, _agent_config(model, output_dir, run_label))
        memory_bytes = instr.sample_memory(model)
        totals = instr.token_totals(tag)
        context_text = _decision_context_from_prompt(output_dir, case_id, model, run_label)

        record = {
            "case_id": case_id, "group": group, "model": model, "run_label": run_label,
            "mode": decision.get("mode", decision.get("effective_mode", "?")),
            "konferenzbeschluss": decision.get("konferenzbeschluss"),
            "begruendung": decision.get("begründung"), "context_text": context_text,
            "metrics": totals, "memory_bytes": memory_bytes, "error": None,
        }
        # Clear any stale error marker *before* writing the success record: if something between
        # these two lines were to fail, neither file would be left behind, which correctly
        # triggers a retry on the next run — rather than success-record-plus-stale-error-record.
        _error_path(output_dir, model, case_id, run_label).unlink(missing_ok=True)
        src.save_json(_raw_path(output_dir, model, case_id, run_label), record)
    except Exception:
        record = {
            "case_id": case_id, "group": group, "model": model, "run_label": run_label,
            "mode": None, "konferenzbeschluss": None, "begruendung": None, "context_text": None,
            "metrics": None, "memory_bytes": None, "error": traceback.format_exc(),
        }
        src.save_json(_error_path(output_dir, model, case_id, run_label), record)

    instr.clear_tag(tag)
    return record


def run_plain_case(case: Dict, model: str, group: str, output_dir: Path) -> Optional[Dict]:
    """Ablation baseline — matches plain_llm.py's real no-context baseline exactly (no
    enrichment, PLAIN_BASELINE_PROMPTS), not "production pipeline minus flowchart". run_label
    is always "plain"."""
    run_label = "plain"
    case_id = Path(case.get("source_file", "unknown")).stem
    if already_done(output_dir, model, case_id, run_label):
        return None

    tag = (group, case_id, model, run_label)
    instr.set_tag(tag)
    _clear_stale_decision_prompts(output_dir, model, case_id, run_label)

    try:
        decision = src.generate_plain_decision(
            case, llm_mode=LLM_MODE, llm_api_key=LLM_API_KEY, decision_model=model,
            temperature=DECISION_TEMPERATURE, prompts_file=PLAIN_BASELINE_PROMPTS,
            prompt_output_dir=_prompt_output_dir(output_dir), prompt_model=model,
            prompt_run_id=run_label,
        )
        totals = instr.token_totals(tag)
        record = {
            "case_id": case_id, "group": group, "model": model, "run_label": run_label,
            "mode": "PLAIN", "konferenzbeschluss": decision.get("konferenzbeschluss"),
            "begruendung": decision.get("begründung"),
            "context_text": _decision_context_from_prompt(output_dir, case_id, model, run_label),
            "metrics": totals, "memory_bytes": instr.sample_memory(model), "error": None,
        }
        # Clear any stale error marker *before* writing the success record: if something between
        # these two lines were to fail, neither file would be left behind, which correctly
        # triggers a retry on the next run — rather than success-record-plus-stale-error-record.
        _error_path(output_dir, model, case_id, run_label).unlink(missing_ok=True)
        src.save_json(_raw_path(output_dir, model, case_id, run_label), record)
    except Exception:
        record = {
            "case_id": case_id, "group": group, "model": model, "run_label": run_label,
            "mode": None, "konferenzbeschluss": None, "begruendung": None, "context_text": None,
            "metrics": None, "memory_bytes": None, "error": traceback.format_exc(),
        }
        src.save_json(_error_path(output_dir, model, case_id, run_label), record)

    instr.clear_tag(tag)
    return record
```

**Note for Task 7/8 (review sheet / report):** raw records now live in two shapes per case×model
— `{case_id}__{run_label}.json` (success) and `{case_id}__{run_label}_error.json` (failure, if
the most recent attempt failed). Both must be globbed and included so a failed case is visible in
`review.xlsx`/`report.html` rather than silently missing, per the design's error-handling intent.

- [ ] **Step 2: Verify resumability logic — including retry-on-failure — without calling any LLM**

```bash
HemaGuide_venv\Scripts\python.exe -c "
from pathlib import Path
from bench_spark.pipeline import already_done, _raw_path, _error_path
import src

out_dir = Path('results/_tmp_pipeline_check')
p = _raw_path(out_dir, 'qwen3:8b', 'case1', 'main')
ep = _error_path(out_dir, 'qwen3:8b', 'case1', 'main')
assert p.name == 'case1__main.json', p
assert ep.name == 'case1__main_error.json', ep

assert not already_done(out_dir, 'qwen3:8b', 'case1', 'main')
src.save_json(ep, {'error': 'boom'})
assert not already_done(out_dir, 'qwen3:8b', 'case1', 'main'), 'an error record must NOT count as done'
src.save_json(p, {'dummy': True})
assert already_done(out_dir, 'qwen3:8b', 'case1', 'main'), 'a success record must count as done'
print('OK', p, ep)
"
```

Expected: prints `OK ...` — confirms the model-name sanitization, the success/error filename
split, and that only a *successful* record makes `already_done` return True (an error record
alone must not — this is what makes a transient failure retryable on the next run).

- [ ] **Step 3: Verify `_decision_context_from_prompt`, `_clear_stale_decision_prompts`, and
  `clear_tag` without calling any LLM**

```bash
HemaGuide_venv\Scripts\python.exe -c "
from pathlib import Path
from bench_spark.pipeline import _decision_context_from_prompt, _clear_stale_decision_prompts, _prompt_output_dir
from bench_spark import instrumentation as instr
from bench_spark.instrumentation import CapturedCall

out_dir = Path('results/bench_spark/_tmp_check')
prompt_dir = out_dir / 'prompts'
prompt_dir.mkdir(parents=True, exist_ok=True)
assert _prompt_output_dir(out_dir) == 'bench_spark\\_tmp_check\\prompts' or _prompt_output_dir(out_dir) == 'bench_spark/_tmp_check/prompts'

f = prompt_dir / 'case1__gpt-oss-20b__decision_context__run_main.txt'
f.write_text(
    '=== PROMPT ===\n=== SYSTEM ===\nFLOWCHART TEXT HERE\n\n=== USER ===\nFall: ...\n\n'
    '=== RESPONSE ===\n{\"konferenzbeschluss\": \"X\"}\n',
    encoding='utf-8',
)
ctx = _decision_context_from_prompt(out_dir, 'case1', 'gpt-oss:20b', 'main')
assert ctx == 'FLOWCHART TEXT HERE', repr(ctx)
assert _decision_context_from_prompt(out_dir, 'no_such_case', 'gpt-oss:20b', 'main') is None

# stale-file cleanup: a leftover file from a different mode (interrupted prior attempt) must be
# removed before the next attempt, so _decision_context_from_prompt can never pick it up
stale = prompt_dir / 'case1__gpt-oss-20b__decision_plain__run_main.txt'
stale.write_text('=== SYSTEM ===\nSTALE\n\n=== USER ===\nx', encoding='utf-8')
_clear_stale_decision_prompts(out_dir, 'gpt-oss:20b', 'case1', 'main')
assert not f.exists() and not stale.exists(), 'both decision_* files for this case/model/run should be gone'

tag = ('g', 'c', 'm', 'main')
instr._calls.append(CapturedCall(tag=tag, kind='decision', model='m', messages=[],
                                  wall_seconds=1.0, prompt_tokens=1, eval_tokens=1, eval_seconds=1.0))
assert instr.calls_for_tag(tag)
instr.clear_tag(tag)
assert not instr.calls_for_tag(tag)
print('OK')
"
```

Expected: prints `OK` — confirms the file-based context lookup correctly extracts just the
SYSTEM section (not the whole file), returns `None` when no matching file exists,
`_clear_stale_decision_prompts` removes prior-attempt files before a new attempt runs, and
`clear_tag` actually removes entries for that tag while leaving others untouched.

- [ ] **Step 4: Clean up and commit**

```bash
rm -rf "C:\Users\veronika.stiegler\Documents\HemaGuide\results\_tmp_pipeline_check"
rm -rf "C:\Users\veronika.stiegler\Documents\HemaGuide\results\bench_spark\_tmp_check"
git add bench_spark/pipeline.py bench_spark/instrumentation.py
git commit -m "Fix pipeline runner: retryable errors, stale-prompt cleanup, real plain baseline, smoke-test isolation"
```

---

### Task 7: Review sheet (`review.xlsx`)

**Files:**
- Create: `bench_spark/review_sheet.py`

**Note (post-review revision):** code review found two real crash risks in the first version —
(1) `df.to_excel(...)` raises `IllegalCharacterError` if any free-text field contains an XML
control character (plausible from a quantized/experimental local model's output), which would
destroy the *entire* `review.xlsx` for the group over one bad cell; (2) the per-file `json.load`
loop had no error isolation, so one corrupt/partially-written raw record (possible under I/O
failure) would also kill the whole report. Both fixed below: free-text fields are sanitized, and
a bad file is skipped with a warning instead of propagating.

- [ ] **Step 1: Write the module**

```python
"""Builds review.xlsx for one group: one row per case × model × run_label, with the judge's
pre-assessment and empty columns for the human reviewer."""
import json
import re
from pathlib import Path

import pandas as pd

from bench_spark.config import ULM_TOKEN_NOTE

COLUMNS = [
    "case_id", "modus", "flowchart_quelle", "model", "generierter_beschluss",
    "generierte_begruendung", "grounding_urteil", "grounding_notiz", "korrektheit_urteil",
    "korrektheit_notiz", "echter_beschluss", "kontext_anmerkung", "tokens_pro_sekunde",
    "fehler", "korrekt_manuell", "anmerkung_manuell",
]

# Control characters openpyxl refuses to write to a cell (XML 1.0 doesn't allow them). A
# quantized/experimental local model can plausibly emit these in free-text output — stripping
# them keeps one garbled cell from destroying the whole review.xlsx after a multi-hour run.
_ILLEGAL_XLSX_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _xlsx_safe(text) -> str:
    if not text:
        return ""
    return _ILLEGAL_XLSX_CHARS.sub("", str(text))


def _mode_and_source(run_label: str) -> tuple:
    if run_label == "plain":
        return "Plain", "-"
    if run_label == "ulm":
        return "Guideline", "Ulm"
    return "Guideline", "Standard"


def _run_label_from_mode_and_source(modus, source) -> str:
    """Inverse of _mode_and_source — used to rebuild the (case_id, model, run_label) identity of
    a row read back from a previously-written review.xlsx, so manual notes can be matched up."""
    if modus == "Plain":
        return "plain"
    if source == "Ulm":
        return "ulm"
    return "main"


def load_manual_notes(output_path: Path) -> dict:
    """Carries forward the human reviewer's korrekt_manuell/anmerkung_manuell columns from a
    previously-written review.xlsx, keyed by (case_id, model, run_label). Without this, re-running
    the benchmark (e.g. to finish a group that was interrupted, or to add a model later) would
    silently wipe manual review work already recorded in the spreadsheet, since write_review_sheet
    rebuilds the file from the raw JSON records every time — a real gap found in Task 10's review,
    since the README explicitly encourages re-running to resume."""
    if not output_path.exists():
        return {}
    try:
        existing = pd.read_excel(output_path)
    except Exception:
        return {}
    notes = {}
    for _, row in existing.iterrows():
        run_label = _run_label_from_mode_and_source(row.get("modus"), row.get("flowchart_quelle"))
        korrekt = row.get("korrekt_manuell")
        anmerkung = row.get("anmerkung_manuell")
        korrekt = korrekt if isinstance(korrekt, str) and korrekt else ""
        anmerkung = anmerkung if isinstance(anmerkung, str) and anmerkung else ""
        if korrekt or anmerkung:
            key = (row.get("case_id"), row.get("model"), run_label)
            notes[key] = {"korrekt_manuell": korrekt, "anmerkung_manuell": anmerkung}
    return notes


def build_review_rows(raw_records: list, judge_verdicts: dict, ground_truths: dict,
                       manual_notes: dict = None) -> list:
    """raw_records: list of the dicts written by pipeline.run_case/run_plain_case.
    judge_verdicts: {(case_id, model, run_label): judge.judge_decision(...) result}.
    ground_truths: {case_id: real decision text or None}.
    manual_notes: {(case_id, model, run_label): {"korrekt_manuell", "anmerkung_manuell"}},
        carried forward from a previous review.xlsx via load_manual_notes — see its docstring.
    """
    manual_notes = manual_notes or {}
    rows = []
    for rec in raw_records:
        modus, source = _mode_and_source(rec["run_label"])
        key = (rec["case_id"], rec["model"], rec["run_label"])
        verdict = judge_verdicts.get(key, {})
        notes = manual_notes.get(key, {})
        metrics = rec.get("metrics") or {}
        rows.append({
            "case_id": rec["case_id"],
            "modus": modus,
            "flowchart_quelle": source,
            "model": rec["model"],
            "generierter_beschluss": _xlsx_safe(rec.get("konferenzbeschluss")),
            "generierte_begruendung": _xlsx_safe(rec.get("begruendung")),
            "grounding_urteil": verdict.get("grounding", ""),
            "grounding_notiz": _xlsx_safe(verdict.get("grounding_notiz", "")),
            "korrektheit_urteil": verdict.get("korrektheit", ""),
            "korrektheit_notiz": _xlsx_safe(verdict.get("korrektheit_notiz", "")),
            "echter_beschluss": _xlsx_safe(ground_truths.get(rec["case_id"])),
            "kontext_anmerkung": ULM_TOKEN_NOTE if rec["run_label"] == "ulm" else "",
            "tokens_pro_sekunde": round(metrics.get("tokens_per_second", 0.0), 1),
            "fehler": _xlsx_safe(rec.get("error")),
            "korrekt_manuell": notes.get("korrekt_manuell", ""),
            "anmerkung_manuell": notes.get("anmerkung_manuell", ""),
        })
    return rows


def write_review_sheet(raw_dir: Path, judge_verdicts: dict, ground_truths: dict, output_path: Path):
    manual_notes = load_manual_notes(output_path)
    raw_records = []
    for model_dir in sorted(raw_dir.glob("*")):
        if not model_dir.is_dir():
            continue
        for f in sorted(model_dir.glob("*.json")):
            # A single corrupt/partially-written raw file (e.g. an I/O error mid-write during a
            # multi-hour run) must not take down the whole review.xlsx — skip and keep going,
            # same error-isolation philosophy as pipeline.py's per-case try/except.
            try:
                with open(f, "r", encoding="utf-8") as fh:
                    raw_records.append(json.load(fh))
            except (json.JSONDecodeError, OSError) as e:
                print(f"WARNUNG: konnte {f} nicht lesen, wird übersprungen: {e}")

    rows = build_review_rows(raw_records, judge_verdicts, ground_truths, manual_notes)
    df = pd.DataFrame(rows, columns=COLUMNS)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(output_path, index=False, engine="openpyxl")
```

- [ ] **Step 2: Verify with synthetic records (no LLM needed)**

```bash
HemaGuide_venv\Scripts\python.exe -c "
from pathlib import Path
from bench_spark.review_sheet import build_review_rows, write_review_sheet
import pandas as pd

records = [
    {'case_id': 'case1', 'model': 'gpt-oss:20b', 'run_label': 'main', 'konferenzbeschluss': 'X',
     'begruendung': 'Y', 'metrics': {'tokens_per_second': 12.3}, 'error': None},
    {'case_id': 'case1', 'model': 'gpt-oss:20b', 'run_label': 'plain', 'konferenzbeschluss': 'Z',
     'begruendung': 'W', 'metrics': {'tokens_per_second': 9.8}, 'error': None},
]
verdicts = {('case1', 'gpt-oss:20b', 'main'): {'grounding': 'grounded', 'grounding_notiz': 'ok',
             'korrektheit': 'kein_judge_urteil_moeglich', 'korrektheit_notiz': 'kein Judge-Urteil möglich'}}
rows = build_review_rows(records, verdicts, {})
assert rows[0]['grounding_urteil'] == 'grounded', rows
assert rows[1]['grounding_urteil'] == '', rows
assert rows[0]['korrektheit_notiz'] == 'kein Judge-Urteil möglich', rows

out = Path('results/_tmp_review_check.xlsx')
df = pd.DataFrame(rows)
df.to_excel(out, index=False)
assert out.exists()
reloaded = pd.read_excel(out)
assert len(reloaded) == 2
print('OK')
"
```

Expected: prints `OK` — confirms row-building logic and that pandas/openpyxl actually write and
re-read a real `.xlsx` file.

- [ ] **Step 3: Clean up and commit**

```bash
rm -f "C:\Users\veronika.stiegler\Documents\HemaGuide\results\_tmp_review_check.xlsx"
git add bench_spark/review_sheet.py
git commit -m "Add review.xlsx builder"
```

---

### Task 8: HTML report

**Files:**
- Create: `bench_spark/report.py`

**Note (issues caught during planning, before implementation — same class of bug found in Tasks
6/7's code review, applied proactively here):**
- The original draft of this module had no error isolation around per-file `json.load`, the same
  gap Task 7's review found and fixed — applied here too from the start.
- The original draft also computed the performance charts (tok/s, latency, memory) from *all*
  `main`/`plain` records, including failed ones. A failed case has `metrics: None`/
  `memory_bytes: None`, which `_load_metrics_df` defaults to `0.0`/`0` — averaging those zeros in
  with `groupby(...).mean()` would silently drag down a model's reported speed/memory numbers for
  every case it failed on, which is exactly the kind of number this report exists to get right for
  a hardware-purchase decision. Fixed by excluding error records from the chart data (`n_errors`
  is still reported separately, so failures stay visible, just not blended into the averages).

- [ ] **Step 1: Write the module**

```python
"""Builds a self-contained, offline-capable report.html for one group using Plotly (Plotly JS
embedded inline, so it renders on Spark without internet)."""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.io as pio


def _load_metrics_df(raw_dir: Path) -> pd.DataFrame:
    rows = []
    for model_dir in sorted(raw_dir.glob("*")):
        if not model_dir.is_dir():
            continue
        for f in sorted(model_dir.glob("*.json")):
            try:
                with open(f, "r", encoding="utf-8") as fh:
                    rec = json.load(fh)
            except (json.JSONDecodeError, OSError) as e:
                print(f"WARNUNG: konnte {f} nicht lesen, wird übersprungen: {e}")
                continue
            metrics = rec.get("metrics") or {}
            rows.append({
                "case_id": rec["case_id"],
                "model": rec["model"],
                "run_label": rec["run_label"],
                "tokens_per_second": metrics.get("tokens_per_second", 0.0),
                "wall_seconds": metrics.get("wall_seconds", 0.0),
                "memory_gb": (rec.get("memory_bytes") or 0) / 1e9,
                "error": rec.get("error"),
            })
    return pd.DataFrame(rows)


def build_report_html(raw_dir: Path, group: str, output_path: Path):
    df = _load_metrics_df(raw_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if df.empty:
        output_path.write_text(
            f"<h1>{group}</h1><p>Keine Ergebnisse gefunden in {raw_dir}.</p>", encoding="utf-8"
        )
        return

    n_errors = df["error"].notna().sum()
    ok_df = df[df["error"].isna()]  # failed cases are reported separately (n_errors), never
                                     # blended into the performance averages below

    main_df = ok_df[ok_df["run_label"].isin(["main", "plain"])]
    figs = []
    if not main_df.empty:
        fig_speed = px.bar(
            main_df.groupby(["model", "run_label"], as_index=False)["tokens_per_second"].mean(),
            x="model", y="tokens_per_second", color="run_label", barmode="group",
            title=f"{group}: Tokens/Sekunde pro Modell",
        )
        fig_latency = px.box(
            main_df, x="model", y="wall_seconds", color="run_label",
            title=f"{group}: Laufzeit pro Fall (Sekunden)",
        )
        figs = [fig_speed, fig_latency]

        # A missing memory reading (None) is excluded rather than treated as "0 GB used" — a
        # single failed /api/ps sample must not drag a model's reported footprint down. Both
        # mean and max are shown: for a hardware-purchase decision, the worst-case (max) context
        # a model will actually be asked to hold matters at least as much as the typical case.
        mem_df = main_df.dropna(subset=["memory_gb"])
        if not mem_df.empty:
            mem_stats = mem_df.groupby("model")["memory_gb"].agg(mean="mean", max="max").reset_index()
            mem_stats = mem_stats.melt(id_vars="model", value_vars=["mean", "max"],
                                        var_name="statistik", value_name="memory_gb")
            fig_memory = px.bar(
                mem_stats, x="model", y="memory_gb", color="statistik", barmode="group",
                title=f"{group}: Speicherverbrauch pro Modell (GB, Mittelwert vs. Maximum)",
            )
            figs.append(fig_memory)

    ulm_df = ok_df[ok_df["run_label"] == "ulm"]
    if not ulm_df.empty:
        standard_subset = ok_df[(ok_df["run_label"] == "main") & (ok_df["case_id"].isin(ulm_df["case_id"]))]
        compare_df = pd.concat([standard_subset, ulm_df])
        fig_ulm = px.bar(
            compare_df.groupby(["model", "run_label"], as_index=False)["tokens_per_second"].mean(),
            x="model", y="tokens_per_second", color="run_label", barmode="group",
            title=f"{group}: Standard vs. Ulm-Flowchart (nur ulm_case_ids-Teilmenge)",
        )
        figs.append(fig_ulm)

    html_parts = [f"<h1>Spark Benchmark — {group}</h1>",
                  f"<p>{len(df)} Läufe, {n_errors} Fehler.</p>"]

    # A model that fails every case in a group would otherwise just be silently absent from
    # every chart above — indistinguishable from "not part of this run" at a glance.
    failed_models = []
    for model_name in sorted(df["model"].unique()):
        model_df = df[(df["model"] == model_name) & (df["run_label"] == "main")]
        if not model_df.empty and model_df["error"].notna().all():
            failed_models.append((model_name, len(model_df)))
    if failed_models:
        items = "".join(f"<li>{m}: alle {n} Fälle fehlgeschlagen — keine Diagramm-Daten</li>"
                         for m, n in failed_models)
        html_parts.append(f"<p><strong>Achtung:</strong></p><ul>{items}</ul>")

    if not figs:
        html_parts.append("<p>Keine erfolgreichen Läufe — keine Diagramme verfügbar.</p>")
    for i, fig in enumerate(figs):
        html_parts.append(pio.to_html(fig, full_html=False,
                                       include_plotlyjs=(i == 0)))
    output_path.write_text("\n".join(html_parts), encoding="utf-8")
```

**Post-review addendum:** two further fixes landed after code review: (1) `memory_gb` is now
`None` (not `0.0`) when `/api/ps` didn't return a reading, excluded from the memory chart rather
than silently zero-contaminating a model's average; the memory chart now shows mean **and** max
(peak context matters at least as much as typical for a hardware sizing decision); (2) a model
that fails 100% of its cases in a group is called out explicitly in the summary, since it would
otherwise just be absent from every chart — indistinguishable from "not tested."

- [ ] **Step 2: Verify with synthetic raw JSON files (no LLM needed)**

```bash
HemaGuide_venv\Scripts\python.exe -c "
from pathlib import Path
import src
from bench_spark.report import build_report_html, _load_metrics_df

raw_dir = Path('results/_tmp_report_check/raw')
src.save_json(raw_dir / 'gpt-oss-20b' / 'case1__main.json', {
    'case_id': 'case1', 'model': 'gpt-oss:20b', 'run_label': 'main',
    'metrics': {'tokens_per_second': 15.2, 'wall_seconds': 4.1}, 'memory_bytes': 14_000_000_000,
    'error': None,
})
# a failed case must not drag the average down to (15.2 + 0.0) / 2 = 7.6
src.save_json(raw_dir / 'gpt-oss-20b' / 'case2__main_error.json', {
    'case_id': 'case2', 'model': 'gpt-oss:20b', 'run_label': 'main',
    'metrics': None, 'memory_bytes': None, 'error': 'RuntimeError: boom',
})
(raw_dir / 'gpt-oss-20b' / 'corrupt.json').write_text('{not valid json', encoding='utf-8')

df = _load_metrics_df(raw_dir)
assert len(df) == 2, df  # corrupt.json skipped, both real records loaded

out = Path('results/_tmp_report_check/report.html')
build_report_html(raw_dir, 'smoke', out)
assert out.exists()
text = out.read_text(encoding='utf-8')
# Plotly JSON-escapes forward slashes in the embedded figure spec (Tokens/Sekunde ->
# Tokens/Sekunde), so check both words rather than the literal slash.
assert 'Tokens' in text and 'Sekunde' in text, 'chart title text missing'
assert 'plotly' in text.lower()
assert '2 Läufe, 1 Fehler' in text, text  # error count surfaced in the summary line
print('OK', out.stat().st_size, 'bytes')
"
```

Expected: prints `OK <size> bytes` with a non-trivial size (Plotly JS embedded inline makes this
several hundred KB — that's expected and correct for offline use on Spark). Confirms the corrupt
file is skipped rather than crashing the whole report, and that the error record doesn't get
averaged into the speed/memory charts.

- [ ] **Step 3: Clean up and commit**

```bash
rm -rf "C:\Users\veronika.stiegler\Documents\HemaGuide\results\_tmp_report_check"
git add bench_spark/report.py
git commit -m "Add Plotly HTML report builder"
```

---

### Task 9: CLI entrypoint and orchestration

**Files:**
- Create: `bench_spark.py`

- [ ] **Step 1: Write the module**

**Post-review addendum (apply from the start):** code review found a Critical issue (the judge
loop's `src.load_json(f)` had no error isolation, unlike every sibling reader — one corrupt file
would crash every future run forever since `already_done()` only checks existence) and two
Important ones (silent no-op when `ulm_case_ids` is set but `ULM_FLOWCHART_FILE` is missing;
`--smoke-test`'s help text didn't mention the judge always uses the real `gpt-oss:120b`
regardless of mode — intentional, since smoke-test should validate the whole pipeline including
judging, but needs to say so). All three are folded into the code below.

```python
"""Spark model benchmark — CLI entrypoint.

Usage:
    python bench_spark.py               # full run, all groups, all models, resumable
    python bench_spark.py --smoke-test  # 1 case per group, fastest decision model only

Note: --smoke-test only limits the DECISION model (SMOKETEST_MODEL). The judge ("Maester
Truesight") always runs with the real JUDGE_MODEL (gpt-oss:120b) regardless of mode — smoke-test
is meant to validate the whole pipeline including judging, so a missing/broken judge model should
surface here rather than only during the real multi-hour run.
"""
import argparse
import json
import logging
from pathlib import Path

import src
from bench_spark import config as cfg
from bench_spark import instrumentation as instr
from bench_spark.cases import extract_group_cases, load_ground_truth
from bench_spark.pipeline import run_case, run_plain_case
from bench_spark.ulm_flowchart import use_ulm_flowchart
from bench_spark.judge import judge_decision
from bench_spark.review_sheet import write_review_sheet
from bench_spark.report import build_report_html

logger = logging.getLogger("bench_spark")


def _case_id(case: dict) -> str:
    return Path(case.get("source_file", "unknown")).stem


def _run_group(group: str, group_cfg: dict, models: list, output_dir: Path, case_limit: int = None):
    logger.info(f"=== Gruppe: {group} ===")
    # Extraction runs LLM calls of its own (see cases.py) before any per-case tag is set for this
    # group — reset to a neutral tag first so those calls aren't attributed to whatever tag was
    # last active (e.g. the previous group's last case, if this isn't the first group).
    instr.set_tag(None)
    query_files = [f for f in group_cfg["input"].glob("*.docx") if not f.name.startswith("~")]
    cases = extract_group_cases(group_cfg["input"], cfg.LLM_MODE, cfg.LLM_API_KEY)
    instr.clear_tag(None)  # drop extraction-phase calls now that their metrics are irrelevant
    if len(cases) < len(query_files):
        extracted_stems = {Path(c.get("source_file", "")).stem for c in cases}
        failed = [f.stem for f in query_files if f.stem not in extracted_stems]
        logger.warning(
            f"{len(failed)}/{len(query_files)} Fall/Fälle in {group} konnten nicht extrahiert "
            f"werden und fehlen in allen Ergebnissen dieser Gruppe: {', '.join(sorted(failed))}"
        )
    if case_limit:
        cases = cases[:case_limit]
    if not cases:
        logger.warning(f"Keine Fälle in {group_cfg['input']} gefunden — Gruppe übersprungen.")
        return

    ground_truths = {_case_id(c): load_ground_truth(_case_id(c), group_cfg["ground_truth"])
                      for c in cases}

    ulm_ready = cfg.ULM_FLOWCHART_FILE.exists()
    if group_cfg["ulm_case_ids"] and not ulm_ready:
        logger.warning(
            f"{group}: ulm_case_ids ist gesetzt, aber {cfg.ULM_FLOWCHART_FILE} fehlt — "
            "der Standard-vs-Ulm-Vergleich für diese Gruppe wird komplett übersprungen."
        )

    for model in models:
        for case in cases:
            run_case(case, model, group, output_dir)
            if group_cfg["run_ablation"]:
                run_plain_case(case, model, group, output_dir)
            if _case_id(case) in group_cfg["ulm_case_ids"] and ulm_ready:
                with use_ulm_flowchart(cfg.ULM_FLOWCHART_FILE):
                    run_case(case, model, group, output_dir, run_label="ulm")

    raw_dir = output_dir / "raw"
    judge_verdicts = {}
    for model_dir in sorted(raw_dir.glob("*")):
        for f in sorted(model_dir.glob("*.json")):
            # A corrupt/partially-written raw file (non-atomic save_json interrupted mid-write)
            # must not permanently block every future run — already_done() only checks file
            # existence, so a file that can never be parsed here would otherwise crash this loop
            # on every single restart forever. Skip and warn instead.
            try:
                rec = src.load_json(f)
            except (json.JSONDecodeError, OSError) as e:
                logger.warning(f"Konnte {f} nicht lesen, wird übersprungen: {e}")
                continue
            if rec.get("error") or not rec.get("konferenzbeschluss"):
                continue
            key = (rec["case_id"], rec["model"], rec["run_label"])
            # Resumability: a previous run may have already judged this record — the verdict was
            # written back into the same raw file, so re-running the judge (gpt-oss:120b, the
            # slowest model) on an already-judged case is skipped rather than redone.
            if rec.get("judge_verdict"):
                judge_verdicts[key] = rec["judge_verdict"]
                continue
            gt = ground_truths.get(rec["case_id"])
            try:
                verdict = judge_decision(rec["konferenzbeschluss"], rec.get("context_text"), gt)
            except Exception as e:
                # A malformed/non-JSON judge response must not abort the whole benchmark run —
                # same error-isolation principle as run_case/run_plain_case. The placeholder is
                # visible in review.xlsx rather than silently missing.
                logger.warning(f"Judge fehlgeschlagen für {key}: {e}")
                verdict = {
                    "grounding": "judge_fehler", "grounding_notiz": str(e),
                    "korrektheit": "judge_fehler", "korrektheit_notiz": str(e),
                }
            judge_verdicts[key] = verdict
            rec["judge_verdict"] = verdict
            src.save_json(f, rec)

    write_review_sheet(raw_dir, judge_verdicts, ground_truths, output_dir / "review.xlsx")
    build_report_html(raw_dir, group, output_dir / "report.html")
    logger.info(f"Fertig: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Spark model benchmark")
    parser.add_argument("--smoke-test", action="store_true",
                         help="1 case per group, gpt-oss:20b as decision model (judge still uses "
                              "the real gpt-oss:120b), separate output dir")
    args = parser.parse_args()

    src.setup_logging(level="INFO")
    instr.install()

    if args.smoke_test:
        models = [cfg.SMOKETEST_MODEL]
        base_output = cfg.SMOKETEST_OUTPUT_DIR
        case_limit = 1
    else:
        models = cfg.DECISION_MODELS
        base_output = cfg.OUTPUT_DIR
        case_limit = None

    for group, group_cfg in cfg.CASE_GROUPS.items():
        _run_group(group, group_cfg, models, base_output / group, case_limit)

    logger.info("Alle Gruppen abgeschlossen.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Sanity-check the module imports and CLI parses, without running any case**

```bash
HemaGuide_venv\Scripts\python.exe bench_spark.py --help
```

Expected: argparse help output listing `--smoke-test`, no import errors. (This does not exercise
`_run_group` — that requires real case files and Ollama, which only exist on Spark; the
`--smoke-test` run on Spark, per the README in Task 10, is the real end-to-end check.)

- [ ] **Step 3: Commit**

```bash
git add bench_spark.py
git commit -m "Add bench_spark.py CLI entrypoint"
```

---

### Task 10: README

**Files:**
- Create: `BENCH_SPARK_README.md`

- [ ] **Step 1: Write the README**

```markdown
# Spark Model Benchmark — Anleitung

Benchmarkt die 5 lokalen Ollama-Modelle auf Spark gegen die 10 Heidelberg-Testfälle und eure
anonymisierten LYM/LEU-Tumorboard-Fälle, über die echte HemaGuide-Pipeline. Ergebnis pro Gruppe:
`review.xlsx` (Basis für den manuellen Korrektheits-Check) und `report.html` (Tokens/Sekunde,
Latenz, Speicherverbrauch pro Modell).

## 1. Fälle ablegen

```
query_input/heidelberg_test/                  10 Heidelberg-Testfälle (.docx)
query_input/heidelberg_test_ground_truth/     gleicher Dateiname, nur der echte Beschluss
query_input/lym_real/                         anonymisierte LYM-Fälle (.docx)
query_input/lym_real_ground_truth/            gleicher Dateiname, nur der echte Beschluss
query_input/leu_real/                         anonymisierte LEU-Fälle (.docx)
query_input/leu_real_ground_truth/            gleicher Dateiname, nur der echte Beschluss
```

Ground Truth ist pro Fall optional — fehlt sie, zeigt `review.xlsx` explizit
"kein Judge-Urteil möglich" statt einer leeren Zelle.

Alle diese Ordner sind bereits über `.gitignore` (`query_input/`) ausgeschlossen — die
Patientendaten landen nie im Git-Repo. Das gilt auch für `results/`, wo die generierten
Beschlüsse (abgeleitet aus den echten Fällen) landen — auch dieser Ordner ist per `.gitignore`
ausgeschlossen.

## 2. (Optional) Ulm-Flowchart-Vergleich

Nur nötig, wenn ihr Standard- vs. Ulm-Flowchart für eine Teilmenge LYM/LEU-Fälle vergleichen wollt:

1. Ulm-Flowchart-Dokument (deckt mehrere Entitäten ab) ablegen unter
   `data/flowchart_ulm/flowchart.txt`. Dieser Ordner ist per `.gitignore` ausgeschlossen.
2. In `bench_spark/config.py` bei `CASE_GROUPS["lym_real"]["ulm_case_ids"]` bzw.
   `CASE_GROUPS["leu_real"]["ulm_case_ids"]` die Case-IDs eintragen (Dateiname ohne `.docx`, z.B.
   `["fall_012", "fall_045"]`) — die ~5 Fälle, die zusätzlich mit dem Ulm-Flowchart laufen sollen.

Falls `ulm_case_ids` befüllt ist, aber `data/flowchart_ulm/flowchart.txt` fehlt, bricht der Lauf
nicht ab: es gibt eine deutliche Warnung im Log, und nur der Standard-vs-Ulm-Vergleich für die
betroffene Gruppe wird komplett übersprungen — die normalen Läufe dieser Gruppe laufen trotzdem
durch.

Diese Läufe verwenden deutlich mehr Prompt-Tokens (ein kombiniertes Mehr-Entitäten-Dokument statt
eines Einzel-Entity-Flowcharts) — `review.xlsx` weist das explizit in der Spalte
"kontext_anmerkung" aus, damit es beim Lesen nicht als "Modell ist langsamer" missverstanden
wird. (`report.html`s Ulm-Vergleichschart zeigt nur Tokens/Sekunde, also die reine
Generierungsgeschwindigkeit — nicht die Prompt-Größe; die Token-Anmerkung steht nur in
`review.xlsx`.)

## 3. Smoke-Test (immer zuerst!)

```bash
HemaGuide_venv/bin/python bench_spark.py --smoke-test
```

Läuft in wenigen Minuten durch: je 1 Fall aus jeder der drei Gruppen, mit `gpt-oss:20b` als
Entscheidungsmodell. Der Judge ("Maester Truesight") läuft aber auch im Smoke-Test mit dem
echten `gpt-oss:120b`, nicht mit dem schnellen Smoke-Test-Modell — ein kaputtes Judge-Setup soll
hier auffallen und nicht erst mitten im mehrstündigen vollen Lauf. Ergebnis liegt unter
`results/bench_spark_smoketest/<gruppe>/`. Erst wenn das ohne Fehler durchläuft, den vollen Lauf
starten.

## 4. Voller Lauf

Kann mehrere Stunden dauern (besonders `gpt-oss:120b`). Da Spark per SSH erreicht wird, das
Ganze in `tmux` starten, damit ein Verbindungsabbruch den Lauf nicht killt:

```bash
tmux new -s bench
HemaGuide_venv/bin/python bench_spark.py
# Trennen mit Strg+B, D — später wieder verbinden mit: tmux attach -t bench
```

Der Lauf ist resumable: egal ob er komplett abbricht (Absturz, Internet weg für einen
ADVANCED/MOLECULAR-Fall, manuell gestoppt) oder nur eine einzelne Fall×Modell-Kombination
fehlschlägt (z.B. kurzer Netzwerkaussetzer) — einfach denselben Befehl erneut ausführen. Nur
erfolgreich abgeschlossene Fall×Modell-Kombinationen werden übersprungen; jede fehlgeschlagene
wird beim nächsten Lauf automatisch neu versucht, auch mitten in einem ansonsten erfolgreichen
Durchlauf.

## 5. Ergebnisse

```
results/bench_spark/heidelberg_test/review.xlsx   ← manuell ausfüllen: Spalten "korrekt_manuell",
results/bench_spark/heidelberg_test/report.html      "anmerkung_manuell"
results/bench_spark/lym_real/review.xlsx
results/bench_spark/lym_real/report.html
results/bench_spark/leu_real/review.xlsx
results/bench_spark/leu_real/report.html
```

`report.html` einfach im Browser öffnen (funktioniert offline, Plotly ist eingebettet).
`review.xlsx` hat pro Fall×Modell eine Zeile (bzw. bis zu drei bei Heidelberg-Fällen mit
Plain-Ablation, oder bei Ulm-Fällen: Standard- und Ulm-Lauf stehen als getrennte Zeilen
nebeneinander), inkl. Maester Truesights Grounding- und Korrektheits-Voreinschätzung (bei
fehlender Ground Truth: "kein Judge-Urteil möglich") — die beiden letzten Spalten
("korrekt_manuell", "anmerkung_manuell") sind für euren manuellen Check. Ungültige
Steuerzeichen in Modell-Ausgaben werden dabei automatisch entfernt, und eine einzelne
beschädigte Ergebnisdatei lässt `review.xlsx` nicht komplett scheitern (wird übersprungen, mit
Warnung im Log).

**Wichtig:** `review.xlsx` wird bei jedem Lauf aus den Rohdaten neu aufgebaut — eure Einträge in
"korrekt_manuell"/"anmerkung_manuell" gehen dabei aber **nicht** verloren, auch wenn ihr das
Skript erneut laufen lasst (z. B. um eine unterbrochene Gruppe fertigzustellen): das Skript liest
vor dem Neuschreiben die vorhandene Datei ein und übernimmt eure Notizen anhand von
Fall-ID/Modell/Modus wieder in die neue Version.
```

- [ ] **Step 2: Commit**

```bash
git add BENCH_SPARK_README.md
git commit -m "Add bench_spark usage README"
```

---

## Self-review notes (already applied above)

- Every spec requirement has a task: LYM/LEU separation (config.py `CASE_GROUPS`), per-group
  output (`_run_group` writes to `output_dir / group`), resumability (`already_done` check in
  `pipeline.py`, plus the judge pass's `rec.get("judge_verdict")` skip added during self-review so
  a resumed run doesn't re-run gpt-oss:120b judging on already-judged cases), error isolation
  (try/except writing `error` field, run continues), Ulm ablation
  with token-overhead annotation (`ULM_TOKEN_NOTE` threaded through `pipeline.py` →
  `review_sheet.py`), judge grounding+correctness with the literal
  "kein Judge-Urteil möglich" string, smoke test covering all three groups, README with the
  tmux tip for Spark's SSH access.
- **Post-Task-2-review revision:** the code quality reviewer for Task 2 found that
  `last_decision_context` (inferring "the decision call" from Ollama-call ordering) was unreliable
  because other calls share the same kwargs shape. Task 6 was revised to read the context from the
  saved prompt file instead (deterministic `decision_*` filename prefix, see Task 6's header note
  and the "Important implementation facts" section) — Task 6 also deletes
  `instrumentation.py`'s `last_decision_context` (Task 2's original, unreliable approach) rather
  than leaving it as dead code with a misleading docstring. Task 6 also added `clear_tag` (called
  after each case) and Task 9 resets the tag before extraction, addressing the reviewer's
  unbounded-memory-growth finding.
- No placeholders — every step has real, complete code, not "add error handling here" stubs.
- Naming consistency checked: `run_case`/`run_plain_case`/`already_done`/`_raw_path` in
  `pipeline.py` match their usage in `bench_spark.py`; `judge_decision(...)` signature matches
  both its Task 5 verification call and its Task 9 call site; `write_review_sheet(raw_dir,
  judge_verdicts, ground_truths, output_path)` and `build_report_html(raw_dir, group,
  output_path)` signatures match between definition and call site.
