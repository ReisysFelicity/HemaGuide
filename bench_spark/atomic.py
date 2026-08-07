"""Atomic file writes: write to a temp file in the same directory, then os.replace into the
final path — so a process kill mid-write (SSH drop, OOM, power loss on a multi-hour unattended
Spark run) can never leave a partially-written file at the real path. This matters because
pipeline.already_done() and review_sheet.load_manual_notes() both treat "file exists" as "fully
valid" — a truncated file at the final path would otherwise be silently treated as done (raw
records) or cause manual review notes to be unrecoverable (review.xlsx)."""
import os
from pathlib import Path
from typing import Callable


def atomic_write(path: Path, write_fn: Callable[[Path], None]):
    """write_fn(tmp_path) must fully write the file at tmp_path. On success, tmp_path is
    atomically renamed to path. On any exception, the temp file is removed and the exception is
    re-raised — path is left exactly as it was before the call (untouched, or absent)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        write_fn(tmp_path)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
