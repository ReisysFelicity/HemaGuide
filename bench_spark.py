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
from bench_spark.atomic import atomic_write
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
    query_files = sorted(f for f in group_cfg["input"].glob("*.docx") if not f.name.startswith("~"))
    # Slice *before* extraction, not after: extraction is an LLM call per document, so
    # --smoke-test (case_limit=1) must only ever extract the file(s) it's actually going to run,
    # not the whole group — otherwise a smoke test on a group with many real cases silently takes
    # as long as the full run's extraction phase before it even gets to the actual check.
    if case_limit:
        query_files = query_files[:case_limit]
    cases = extract_group_cases(query_files, cfg.LLM_MODE, cfg.LLM_API_KEY)
    instr.clear_tag(None)  # drop extraction-phase calls now that their metrics are irrelevant
    if len(cases) < len(query_files):
        extracted_stems = {Path(c.get("source_file", "")).stem for c in cases}
        failed = [f.stem for f in query_files if f.stem not in extracted_stems]
        logger.warning(
            f"{len(failed)}/{len(query_files)} Fall/Fälle in {group} konnten nicht extrahiert "
            f"werden und fehlen in allen Ergebnissen dieser Gruppe: {', '.join(sorted(failed))}"
        )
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
            # Judge calls go through the same monkeypatched ollama.Client.chat as everything
            # else, so they'd otherwise accumulate in instrumentation._calls under whatever tag
            # was last active (never cleared) — tag and clear explicitly to bound memory growth
            # across a run that judges every case in every group.
            judge_tag = (group, rec["case_id"], rec["model"], f"judge_{rec['run_label']}")
            instr.set_tag(judge_tag)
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
            instr.clear_tag(judge_tag)
            judge_verdicts[key] = verdict
            rec["judge_verdict"] = verdict
            # Atomic rewrite: this mutates an already-successfully-written raw file just to add
            # the judge verdict — a crash mid-write here must not corrupt data that may represent
            # many minutes of real GPU inference.
            atomic_write(f, lambda tmp, rec=rec: tmp.write_text(
                json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8"))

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
