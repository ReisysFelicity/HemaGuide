"""Drives the real HemaGuide pipeline (extraction already done by cases.py, then enrichment +
run_agent, or the plain-baseline path) for one (case, model) pair, with resumability and
per-case error isolation. Writes one raw JSON file per case per model per run_label."""
import json
import traceback
from pathlib import Path
from typing import Dict, Optional

import src
import agent
from bench_spark import instrumentation as instr
from bench_spark.atomic import atomic_write
from bench_spark.config import (
    LLM_MODE, LLM_API_KEY, EMBEDDING_MODEL, EMBEDDING_API_KEY, N_SIMILAR_CASES,
    DECISION_TEMPERATURE,
)
from plain_llm import PLAIN_BASELINE_PROMPTS
from src.utils import sanitize_model_name


def _atomic_save_json(path: Path, data):
    """Same content/formatting as src.save_json, but crash-safe (temp file + os.replace) — a
    process kill mid-write can never leave a truncated file at `path`, which already_done() and
    every downstream reader treat as either fully absent or fully valid."""
    atomic_write(path, lambda tmp: tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"))


def _diagnose(case: Dict) -> Optional[str]:
    return case.get("sections", {}).get("main_diagnosis")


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
    prefix. _clear_stale_decision_prompts already removed any leftover file before this attempt
    ran, so at most one match is expected."""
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
            "diagnose": _diagnose(case),
            "mode": decision.get("mode", decision.get("effective_mode", "?")),
            "konferenzbeschluss": decision.get("konferenzbeschluss"),
            "begruendung": decision.get("begründung"), "context_text": context_text,
            "metrics": totals, "memory_bytes": memory_bytes, "error": None,
        }
        # Clear any stale error marker *before* writing the success record: if something between
        # these two lines were to fail, neither file would be left behind, which correctly
        # triggers a retry on the next run — rather than success-record-plus-stale-error-record,
        # which would incorrectly look done while also showing a misleading failure.
        _error_path(output_dir, model, case_id, run_label).unlink(missing_ok=True)
        _atomic_save_json(_raw_path(output_dir, model, case_id, run_label), record)
    except Exception:
        record = {
            "case_id": case_id, "group": group, "model": model, "run_label": run_label,
            "diagnose": _diagnose(case),
            "mode": None, "konferenzbeschluss": None, "begruendung": None, "context_text": None,
            "metrics": None, "memory_bytes": None, "error": traceback.format_exc(),
        }
        _atomic_save_json(_error_path(output_dir, model, case_id, run_label), record)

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
            "diagnose": _diagnose(case),
            "mode": "PLAIN", "konferenzbeschluss": decision.get("konferenzbeschluss"),
            "begruendung": decision.get("begründung"),
            "context_text": _decision_context_from_prompt(output_dir, case_id, model, run_label),
            "metrics": totals, "memory_bytes": instr.sample_memory(model), "error": None,
        }
        # See run_case's comment: clearing the stale error marker before writing the success
        # record keeps the crash-in-between case self-healing (retry) rather than leaving a
        # correct success record next to a misleading leftover error record.
        _error_path(output_dir, model, case_id, run_label).unlink(missing_ok=True)
        _atomic_save_json(_raw_path(output_dir, model, case_id, run_label), record)
    except Exception:
        record = {
            "case_id": case_id, "group": group, "model": model, "run_label": run_label,
            "diagnose": _diagnose(case),
            "mode": None, "konferenzbeschluss": None, "begruendung": None, "context_text": None,
            "metrics": None, "memory_bytes": None, "error": traceback.format_exc(),
        }
        _atomic_save_json(_error_path(output_dir, model, case_id, run_label), record)

    instr.clear_tag(tag)
    return record
