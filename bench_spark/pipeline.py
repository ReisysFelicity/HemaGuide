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


def _raw_path(output_dir: Path, model: str, case_id: str, run_label: str) -> Path:
    model_safe = model.replace(":", "-")
    return output_dir / "raw" / model_safe / f"{case_id}__{run_label}.json"


def already_done(output_dir: Path, model: str, case_id: str, run_label: str) -> bool:
    return _raw_path(output_dir, model, case_id, run_label).exists()


def _agent_config(model: str, group: str, run_label: str) -> Dict:
    return {
        "llm_mode": LLM_MODE,
        "llm_api_key": LLM_API_KEY,
        "decision_model": model,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_api_key": EMBEDDING_API_KEY,
        "n_similar_cases": N_SIMILAR_CASES,
        "prompt_output_dir": f"bench_spark/{group}/prompts",
        "prompt_model": model,
        "prompt_run_id": run_label,
    }


def _decision_context_from_prompt(group: str, case_id: str, model: str, run_label: str) -> Optional[str]:
    """Reads the system-prompt content (the flowchart/RAG context actually given to the decision
    model) from the saved prompt file, matched by the deterministic `decision_*` prompt_name
    prefix — see the Task 6 header note for why this replaces call-order inference."""
    model_safe = model.replace(":", "-")
    prompt_dir = Path("results") / "bench_spark" / group / "prompts"
    matches = sorted(prompt_dir.glob(f"{case_id}__{model_safe}__decision_*__run_{run_label}.txt"))
    if not matches:
        return None
    text = matches[-1].read_text(encoding="utf-8")
    if "=== SYSTEM ===" not in text or "=== USER ===" not in text:
        return None
    system_part = text.split("=== SYSTEM ===\n", 1)[1]
    return system_part.split("\n\n=== USER ===")[0]


def run_case(
    case: Dict, model: str, group: str, output_dir: Path, run_label: str = "main",
) -> Optional[Dict]:
    """Runs the full production pipeline (enrich + route + decide) for one case × model.

    Skips (returns None) if already_done(). On failure, writes a `..._error.json` marker instead
    of raising, so the caller can move on to the next case. run_label distinguishes concurrent
    "modes" for the same case (e.g. "main" vs "ulm") in the raw-file name.
    """
    case_id = Path(case.get("source_file", "unknown")).stem
    out_path = _raw_path(output_dir, model, case_id, run_label)
    if out_path.exists():
        return None

    tag = (group, case_id, model, run_label)
    instr.set_tag(tag)

    try:
        enriched = src.enrich_document(case, "query_input", model=model, llm_mode=LLM_MODE,
                                        api_key=LLM_API_KEY)
        decision = agent.run_agent(enriched, _agent_config(model, group, run_label))
        memory_bytes = instr.sample_memory(model)
        totals = instr.token_totals(tag)
        context_text = _decision_context_from_prompt(group, case_id, model, run_label)

        record = {
            "case_id": case_id,
            "group": group,
            "model": model,
            "run_label": run_label,
            "mode": decision.get("mode", decision.get("effective_mode", "?")),
            "konferenzbeschluss": decision.get("konferenzbeschluss"),
            "begruendung": decision.get("begründung"),
            "context_text": context_text,
            "metrics": totals,
            "memory_bytes": memory_bytes,
            "error": None,
        }
    except Exception as e:
        record = {
            "case_id": case_id,
            "group": group,
            "model": model,
            "run_label": run_label,
            "mode": None,
            "konferenzbeschluss": None,
            "begruendung": None,
            "context_text": None,
            "metrics": None,
            "memory_bytes": None,
            "error": f"{e}\n{traceback.format_exc()}",
        }

    src.save_json(out_path, record)
    instr.clear_tag(tag)
    return record


def run_plain_case(case: Dict, model: str, group: str, output_dir: Path) -> Optional[Dict]:
    """Ablation baseline: src.generate_plain_decision, no flowchart/RAG context. run_label='plain'."""
    case_id = Path(case.get("source_file", "unknown")).stem
    out_path = _raw_path(output_dir, model, case_id, "plain")
    if out_path.exists():
        return None

    tag = (group, case_id, model, "plain")
    instr.set_tag(tag)

    try:
        enriched = src.enrich_document(case, "query_input", model=model, llm_mode=LLM_MODE,
                                        api_key=LLM_API_KEY)
        decision = src.generate_plain_decision(
            enriched, llm_mode=LLM_MODE, llm_api_key=LLM_API_KEY, decision_model=model,
            temperature=DECISION_TEMPERATURE, prompt_output_dir=f"bench_spark/{group}/prompts",
            prompt_model=model, prompt_run_id="plain",
        )
        totals = instr.token_totals(tag)
        record = {
            "case_id": case_id, "group": group, "model": model, "run_label": "plain",
            "mode": "PLAIN", "konferenzbeschluss": decision.get("konferenzbeschluss"),
            "begruendung": decision.get("begründung"),
            "context_text": _decision_context_from_prompt(group, case_id, model, "plain"),
            "metrics": totals, "memory_bytes": instr.sample_memory(model), "error": None,
        }
    except Exception as e:
        record = {
            "case_id": case_id, "group": group, "model": model, "run_label": "plain",
            "mode": None, "konferenzbeschluss": None, "begruendung": None, "context_text": None,
            "metrics": None, "memory_bytes": None, "error": f"{e}\n{traceback.format_exc()}",
        }

    src.save_json(out_path, record)
    instr.clear_tag(tag)
    return record
