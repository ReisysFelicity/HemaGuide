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
