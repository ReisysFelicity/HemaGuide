"""Builds review.xlsx for one group: one row per case × model × run_label, with the judge's
pre-assessment and empty columns for the human reviewer."""
import json
from pathlib import Path

import pandas as pd

from bench_spark.config import ULM_TOKEN_NOTE

COLUMNS = [
    "case_id", "modus", "flowchart_quelle", "model", "generierter_beschluss",
    "generierte_begruendung", "grounding_urteil", "grounding_notiz", "korrektheit_urteil",
    "korrektheit_notiz", "echter_beschluss", "kontext_anmerkung", "tokens_pro_sekunde",
    "fehler", "korrekt_manuell", "anmerkung_manuell",
]


def _mode_and_source(run_label: str) -> tuple:
    if run_label == "plain":
        return "Plain", "-"
    if run_label == "ulm":
        return "Guideline", "Ulm"
    return "Guideline", "Standard"


def build_review_rows(raw_records: list, judge_verdicts: dict, ground_truths: dict) -> list:
    """raw_records: list of the dicts written by pipeline.run_case/run_plain_case.
    judge_verdicts: {(case_id, model, run_label): judge.judge_decision(...) result}.
    ground_truths: {case_id: real decision text or None}.
    """
    rows = []
    for rec in raw_records:
        modus, source = _mode_and_source(rec["run_label"])
        key = (rec["case_id"], rec["model"], rec["run_label"])
        verdict = judge_verdicts.get(key, {})
        metrics = rec.get("metrics") or {}
        rows.append({
            "case_id": rec["case_id"],
            "modus": modus,
            "flowchart_quelle": source,
            "model": rec["model"],
            "generierter_beschluss": rec.get("konferenzbeschluss") or "",
            "generierte_begruendung": rec.get("begruendung") or "",
            "grounding_urteil": verdict.get("grounding", ""),
            "grounding_notiz": verdict.get("grounding_notiz", ""),
            "korrektheit_urteil": verdict.get("korrektheit", ""),
            "korrektheit_notiz": verdict.get("korrektheit_notiz", ""),
            "echter_beschluss": ground_truths.get(rec["case_id"]) or "",
            "kontext_anmerkung": ULM_TOKEN_NOTE if rec["run_label"] == "ulm" else "",
            "tokens_pro_sekunde": round(metrics.get("tokens_per_second", 0.0), 1),
            "fehler": rec.get("error") or "",
            "korrekt_manuell": "",
            "anmerkung_manuell": "",
        })
    return rows


def write_review_sheet(raw_dir: Path, judge_verdicts: dict, ground_truths: dict, output_path: Path):
    raw_records = []
    for model_dir in sorted(raw_dir.glob("*")):
        if not model_dir.is_dir():
            continue
        for f in sorted(model_dir.glob("*.json")):
            with open(f, "r", encoding="utf-8") as fh:
                raw_records.append(json.load(fh))

    rows = build_review_rows(raw_records, judge_verdicts, ground_truths)
    df = pd.DataFrame(rows, columns=COLUMNS)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(output_path, index=False, engine="openpyxl")
