"""All settings in one place. Frozen: nothing here changes after the pilot starts."""
import os
from dataclasses import dataclass


def load_env_file(path=".env"):
    """Read KEY=VALUE lines from a .env file in the folder you run from. Real environment variables win."""
    if os.path.exists(path):
        for line in open(path, encoding="utf-8-sig"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env_file()


@dataclass(frozen=True)
class Cfg:
    # panel and arms
    K: int = 20               # panel size (pilot)
    BAND: int = 35            # genes ranked 1..BAND are eligible
    CAP: int = 15             # genes that get the evidence recall in A2 and A3
    # retrieval
    PASSAGES: int = 8         # passages given to the model per criterion
    FETCH: int = 40           # chunks pulled from the index before the gene-name filter
    QUERIES: int = 2          # queries the agent may propose per criterion in a recall
    # groundedness and evidence rules
    GROUND_MIN: float = 1.0   # share of cited quotes that must be found in their passage
    MIN_GROUNDED: int = 4     # grounded criteria (of 8) a gene needs to stay in
    RECALL_BELOW: int = 4     # a criterion scored below this (or missing) gets the recall
    HIGH: float = 0.80        # evidence category "high": mean mapped score at or above
    LOW: float = 0.45         # evidence category "low": at or below
    # statistics screen
    FDR: float = 0.05
    ABS_LFC: float = 1.0
    # audit
    AUDIT_SKIPPED_SAMPLE: int = 5
    SEED: int = 42
    # cost (USD per 1M tokens), fill in from OpenRouter
    PRICE_IN: float = 0.0
    PRICE_OUT: float = 0.0


# DRAFT definitions. Replace with the approved ccRCC wording before the run.
CRITERIA = {
    "pathogenesis": "role of the gene in ccRCC development or progression",
    "immune_microenvironment": "role in the tumour immune microenvironment of ccRCC",
    "tumour_normal_expression": "reported expression difference between ccRCC and normal kidney",
    "prognosis": "association with survival or outcome in ccRCC patients",
    "diagnostic_biomarker": "use or potential as a diagnostic biomarker for ccRCC",
    "tissue_biomarker": "potential as a tissue transcriptional biomarker in ccRCC",
    "drug_target": "status as a drug target in ccRCC",
    "therapeutic_relevance": "link to response or resistance to ccRCC therapy",
}

RUBRIC = ("0 = no evidence; 1-3 = very limited evidence; 4-6 = some evidence requiring "
          "validation; 7-8 = good evidence; 9-10 = strong evidence")


def model_env():
    """Backend settings come from the environment, never from code.
    LLM_BACKEND=groq        needs GROQ_API_KEY and GROQ_MODEL (test runs)
    LLM_BACKEND=openrouter  needs OPENROUTER_API_KEY, OPENROUTER_MODEL, OPENROUTER_PROVIDER (default)
    LLM_BACKEND=local       a llama.cpp / OpenAI-compatible server on your own machine; needs LOCAL_MODEL,
                            optional LOCAL_BASE_URL (default http://127.0.0.1:8080/v1); no key, no daily cap
    A key can also be read from a file: set LLM_KEY_FILE to its path."""
    backend = os.environ.get("LLM_BACKEND") or ("groq" if os.environ.get("GROQ_API_KEY") or os.environ.get("GROQ_MODEL") else "openrouter")
    kf = os.environ.get("LLM_KEY_FILE")
    if backend == "local":
        return {"backend": "local", "model": os.environ["LOCAL_MODEL"], "key": "none",
                "base_url": os.environ.get("LOCAL_BASE_URL", "http://127.0.0.1:8080/v1"), "provider": None}
    if backend == "groq":
        key = open(kf).read().strip() if kf else os.environ["GROQ_API_KEY"]
        return {"backend": "groq", "model": os.environ["GROQ_MODEL"], "key": key,
                "base_url": "https://api.groq.com/openai/v1", "provider": None}
    key = open(kf).read().strip() if kf else os.environ["OPENROUTER_API_KEY"]
    return {"backend": "openrouter", "model": os.environ["OPENROUTER_MODEL"], "key": key,
            "base_url": "https://openrouter.ai/api/v1", "provider": os.environ["OPENROUTER_PROVIDER"]}
