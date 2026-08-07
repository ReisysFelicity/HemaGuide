"""Builds review.xlsx for one group: one row per case × model × run_label, with the judge's
pre-assessment and empty columns for the human reviewer."""
import json
import re
from pathlib import Path

import pandas as pd

from bench_spark.atomic import atomic_write
from bench_spark.config import ULM_TOKEN_NOTE

COLUMNS = [
    "case_id", "diagnose", "modus", "flowchart_quelle", "model", "generierter_beschluss",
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
    rebuilds the file from the raw JSON records every time."""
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
            "diagnose": _xlsx_safe(rec.get("diagnose")),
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
    # Atomic write: a crash mid-write must never leave a corrupted review.xlsx at output_path,
    # since load_manual_notes() (called on the *next* run) would then be unable to recover the
    # human reviewer's korrekt_manuell/anmerkung_manuell notes that were in the previous version.
    atomic_write(output_path, lambda tmp: df.to_excel(tmp, index=False, engine="openpyxl"))
