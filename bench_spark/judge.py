"""Maester Truesight: an LLM judge that rates whether a generated decision is grounded in the
context it was given, and — when a real tumor board decision is available — gives a correctness
pre-assessment to speed up the human reviewer's job. Never the final word on correctness."""
import json
import re

from src.llm import create_client, extract_content
from bench_spark.config import (
    JUDGE_MODEL, JUDGE_DISPLAY_NAME, LLM_MODE, LLM_API_KEY, NO_JUDGE_VERDICT, NO_JUDGE_VERDICT_TEXT,
)

JUDGE_SYSTEM_PROMPT = (
    f"Du bist {JUDGE_DISPLAY_NAME}, ein strenger fachlicher Gutachter für "
    "haematologische Tumorboard-Entscheidungen. Du bekommst einen generierten Konferenzbeschluss, den "
    "Kontext, der dem entscheidenden Modell zur Verfügung stand, und optional den echten "
    "Tumorboard-Beschluss. Antworte NUR mit JSON in diesem Schema:\n"
    '{"grounding": "grounded|teilweise|nicht_grounded", "grounding_notiz": "1-2 Sätze",\n'
    ' "korrektheit": "stimmt_ueberein|teilweise|weicht_ab", "korrektheit_notiz": "1-2 Sätze"}\n'
    '"grounding" bewertet, ob jede Aussage im Beschluss durch den Kontext belegt ist. "korrektheit" '
    "vergleicht den Beschluss mit dem echten Tumorboard-Beschluss, falls einer angegeben ist. "
    'Antworte ausschließlich mit einem der exakten Werte oben (z.B. "grounded"), keine Synonyme '
    "oder deutschen Umschreibungen als Wert."
)


def _build_user_prompt(decision_text: str, context_text: str, ground_truth_text: str) -> str:
    parts = [f"=== GENERIERTER BESCHLUSS ===\n{decision_text}"]
    parts.append(f"=== KONTEXT (dem Modell gegeben) ===\n{context_text or '(kein Kontext, PLAIN-Modus)'}")
    if ground_truth_text:
        parts.append(f"=== ECHTER TUMORBOARD-BESCHLUSS ===\n{ground_truth_text}")
    return "\n\n".join(parts)


def judge_decision(decision_text: str, context_text: str, ground_truth_text: str = None) -> dict:
    """Returns {"grounding", "grounding_notiz", "korrektheit", "korrektheit_notiz"}.

    When ground_truth_text is None, no LLM call for correctness is meaningful — korrektheit is
    hardcoded to NO_JUDGE_VERDICT with the literal "kein Judge-Urteil möglich" note, and only
    grounding is judged by the LLM.
    """
    client = create_client(LLM_MODE, LLM_API_KEY)
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": _build_user_prompt(decision_text, context_text, ground_truth_text)},
    ]
    response = client.chat(model=JUDGE_MODEL, messages=messages, format="json",
                            options={"temperature": 0.0})
    content = extract_content(response)
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    verdict = json.loads(content)

    if not ground_truth_text:
        verdict["korrektheit"] = NO_JUDGE_VERDICT
        verdict["korrektheit_notiz"] = NO_JUDGE_VERDICT_TEXT

    return verdict
