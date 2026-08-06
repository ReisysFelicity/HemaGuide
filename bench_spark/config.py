"""Central configuration for the Spark benchmark. Fill in ulm_case_ids and drop case files into
the directories listed below before running."""
from pathlib import Path

DECISION_MODELS = [
    "gpt-oss:20b",
    "qwen3.6:35b-a3b",
    "gemma4:26b-a4b-it-qat",
    "medgemma:27b",
    "gpt-oss:120b",
]

JUDGE_MODEL = "gpt-oss:120b"
JUDGE_DISPLAY_NAME = "Maester Truesight"

CASE_GROUPS = {
    "heidelberg_test": {
        "input": Path("query_input/heidelberg_test"),
        "ground_truth": Path("query_input/heidelberg_test_ground_truth"),
        "run_ablation": True,
        "ulm_case_ids": [],
    },
    "lym_real": {
        "input": Path("query_input/lym_real"),
        "ground_truth": Path("query_input/lym_real_ground_truth"),
        "run_ablation": False,
        "ulm_case_ids": [],  # fill in ~5 case IDs (filename stems, no .docx) for the Ulm comparison
    },
    "leu_real": {
        "input": Path("query_input/leu_real"),
        "ground_truth": Path("query_input/leu_real_ground_truth"),
        "run_ablation": False,
        "ulm_case_ids": [],  # fill in ~5 case IDs (filename stems, no .docx) for the Ulm comparison
    },
}

# Single combined document covering multiple entities — used verbatim for every ulm_case_ids
# case, regardless of routed entity. See README for how to prepare this file.
ULM_FLOWCHART_FILE = Path("data/flowchart_ulm/flowchart.txt")

OUTPUT_DIR = Path("results/bench_spark")
SMOKETEST_OUTPUT_DIR = Path("results/bench_spark_smoketest")
SMOKETEST_MODEL = "gpt-oss:20b"

OLLAMA_HOST = "http://localhost:11434"
LLM_MODE = "ollama-local"
LLM_API_KEY = "ollama"
EMBEDDING_MODEL = "embeddinggemma:300m"
EMBEDDING_API_KEY = "ollama"
N_SIMILAR_CASES = 3
DECISION_TEMPERATURE = 0.3

NO_JUDGE_VERDICT = "kein_judge_urteil_moeglich"
NO_JUDGE_VERDICT_TEXT = "kein Judge-Urteil möglich"
ULM_TOKEN_NOTE = (
    "Ulm: kombiniertes Mehr-Entitäten-Dokument, höherer Prompt-Tokenverbrauch als Standard-Lauf"
)
