"""Standalone benchmark harness for evaluating local Ollama models on real HemaGuide cases.

Fully additive: every hook into agent.py / plain_llm.py / src/tools.py is a monkeypatch applied
from this package, never a change to those files. See
docs/superpowers/specs/2026-08-06-bench-spark-design.md for the full design.
"""
