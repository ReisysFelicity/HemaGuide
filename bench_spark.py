"""Spark model benchmark — CLI entrypoint.

Usage:
    python bench_spark.py               # full run, all groups, all models, resumable
    python bench_spark.py --smoke-test  # 1 case per group, fastest model only, separate output dir
"""
import argparse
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

    for model in models:
        for case in cases:
            run_case(case, model, group, output_dir)
            if group_cfg["run_ablation"]:
                run_plain_case(case, model, group, output_dir)
            if _case_id(case) in group_cfg["ulm_case_ids"] and cfg.ULM_FLOWCHART_FILE.exists():
                with use_ulm_flowchart(cfg.ULM_FLOWCHART_FILE):
                    run_case(case, model, group, output_dir, run_label="ulm")

    raw_dir = output_dir / "raw"
    judge_verdicts = {}
    for model_dir in sorted(raw_dir.glob("*")):
        for f in sorted(model_dir.glob("*.json")):
            rec = src.load_json(f)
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
                         help="1 case per group, gpt-oss:20b only, separate output dir")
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
