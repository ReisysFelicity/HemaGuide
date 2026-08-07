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
