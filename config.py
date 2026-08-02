"""
Central configuration for the RAG Eval & Observability Platform.

All tunable knobs (chunking, retrieval, models, thresholds, paths) live here so
every module (ingest, rag, eval, observability) reads from one source of truth.
"""

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

CORPUS_DIR = BASE_DIR / "data" / "corpus"
CORPUS_MANIFEST = CORPUS_DIR / "manifest.jsonl"

CHROMA_PERSIST_DIR = str(BASE_DIR / "chroma_db")
CHROMA_COLLECTION_NAME = "medical_reports"

EVAL_DIR = BASE_DIR / "eval"
QA_PAIRS_PATH = EVAL_DIR / "qa_pairs.json"
EVAL_RESULTS_PATH = EVAL_DIR / "results.json"

OBSERVABILITY_DIR = BASE_DIR / "observability"
SQLITE_DB_PATH = str(OBSERVABILITY_DIR / "logs.db")

# --------------------------------------------------------------------------
# Corpus generation
# --------------------------------------------------------------------------
CORPUS_SEED = 42
CORPUS_NUM_DOCS = 220  # within the requested 150-300 range

# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------
CHUNK_SIZE_CHARS = 500
CHUNK_OVERLAP_CHARS = 100

# --------------------------------------------------------------------------
# Embeddings
# --------------------------------------------------------------------------
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# --------------------------------------------------------------------------
# Retrieval / generation
# --------------------------------------------------------------------------
TOP_K = 5

# --------------------------------------------------------------------------
# LLM -- local Ollama server, no API key / no external service required.
# Falls back to retrieval-only mode if the Ollama server isn't reachable.
# --------------------------------------------------------------------------
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:latest")


def _ollama_reachable() -> bool:
    import urllib.request

    try:
        with urllib.request.urlopen(f"{OLLAMA_BASE_URL}/api/version", timeout=2):
            return True
    except Exception:
        return False


LLM_AVAILABLE = _ollama_reachable()

# Local inference has no per-token billing -- estimated_cost_usd is always
# 0.0 and kept only so the observability dashboard's schema doesn't change.

# Retry/backoff for LLM-as-judge calls
JUDGE_MAX_RETRIES = 3
JUDGE_BACKOFF_BASE_SECONDS = 1.5

# --------------------------------------------------------------------------
# Eval thresholds (CI gate) — tuned against the synthetic corpus + qa_pairs.json
# --------------------------------------------------------------------------
MIN_PRECISION_AT_K = 0.5
MIN_RECALL_AT_K = 0.6
MIN_HALLUCINATION_SCORE = 0.7  # avg "supported" score from LLM-as-judge, 0-1 scale
