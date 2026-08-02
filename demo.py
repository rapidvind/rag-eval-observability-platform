"""
End-to-end CLI demo.

Single command that:
    1. Generates the synthetic corpus if it doesn't exist yet.
    2. Ingests it into Chroma if not already indexed.
    3. Runs a handful of sample questions through the RAG pipeline, printing
       answers + sources + timing, and logs each to the observability DB.
    4. Runs the eval suite and prints the summary.

Run:
    python demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import ingest  # noqa: E402
import rag  # noqa: E402
from observability.logger import log_query  # noqa: E402

SAMPLE_QUESTIONS = [
    "What medication is commonly prescribed for hypertension?",
    "What symptoms are associated with Type 2 Diabetes Mellitus?",
    "What lab result would suggest hypothyroidism?",
    "What treatment is typically given for a urinary tract infection?",
    "",  # intentionally empty, to demonstrate the malformed-query edge case
]


def main():
    print("=" * 70)
    print("RAG Eval & Observability Platform -- End-to-End Demo")
    print("=" * 70)

    if config.LLM_AVAILABLE:
        print(f"Ollama reachable at {config.OLLAMA_BASE_URL} -- running in LLM mode ({config.OLLAMA_MODEL}).")
    else:
        print(
            f"Ollama not reachable at {config.OLLAMA_BASE_URL} -- running in RETRIEVAL-ONLY "
            "mode. Answers below are concatenated top-k retrieved chunks, not "
            "LLM-generated text. Hallucination judging will be marked N/A."
        )

    print("\nStep 1/3: Ensuring corpus + Chroma index exist...")
    if not config.CORPUS_MANIFEST.exists():
        from data.generate_corpus import generate_corpus
        generate_corpus()
        print(f"Generated synthetic corpus at {config.CORPUS_DIR}")
    else:
        print(f"Corpus already present at {config.CORPUS_DIR}")

    ingest_result = ingest.ingest(rebuild=False, verbose=True)
    print(f"Ingestion status: {ingest_result}")

    print("\nStep 2/3: Running sample questions through the RAG pipeline...\n")
    for question in SAMPLE_QUESTIONS:
        label = question if question else "(empty string -- edge case test)"
        print("-" * 70)
        print(f"Q: {label}")
        result = rag.answer_question(question, top_k=config.TOP_K)
        print(f"Mode: {result['mode']}")
        print(f"A: {result['answer']}")
        print(
            f"Sources: {[s['chunk_id'] for s in result['sources']]} | "
            f"retrieval={result['retrieval_latency_seconds']:.3f}s "
            f"generation={result['generation_latency_seconds']:.3f}s | "
            f"tokens(prompt/completion)={result['prompt_tokens']}/{result['completion_tokens']} | "
            f"est. cost=${result['estimated_cost_usd']:.5f}"
        )
        log_query(result)

    print("-" * 70)
    print(f"\nAll queries logged to {config.SQLITE_DB_PATH}")
    print("Launch the dashboard with: streamlit run observability/dashboard.py\n")

    print("Step 3/3: Running eval suite...\n")
    from eval.eval_runner import main as eval_main
    exit_code = eval_main()

    print("\nDemo complete.")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
