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


def clear_tag(tag: tuple):
    """Drop captured calls for this tag. Call after a case's metrics have been read and
    persisted, so _calls doesn't grow unbounded across a multi-hour, many-case run (each capture
    includes full message text, e.g. flowchart content, not just token counts)."""
    global _calls
    _calls = [c for c in _calls if c.tag != tag]
