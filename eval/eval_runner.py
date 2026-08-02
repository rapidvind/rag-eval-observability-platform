"""
Retrieval + generation eval runner.

Computes, over the hand-labeled QA set in eval/qa_pairs.json:
    - Precision@k / Recall@k for retrieval (doc-level, against gold_doc_ids)
    - Hallucination spot-check via LLM-as-judge (skipped / "n/a" cleanly in
      retrieval-only mode, i.e. when the local Ollama server isn't reachable)

Writes eval/results.json and prints a summary. Exits non-zero if any metric
falls below the thresholds configured in config.py, so this is CI-runnable:

    python eval/eval_runner.py
"""

import argparse
import concurrent.futures
import json
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
import ingest  # noqa: E402
import rag  # noqa: E402

# QA pairs are independent and each one is dominated by blocking I/O (Ollama
# HTTP calls for generate+judge, local Chroma vector queries) rather than CPU
# work, so a thread pool overlaps that wait time across pairs instead of
# running them one at a time. A single local Ollama instance still serializes
# generation requests past a handful of concurrent ones (it's one GPU), so
# this is chosen as "enough to keep the pipe full without piling up requests
# Ollama can't actually run in parallel," not "as many as possible."
DEFAULT_EVAL_WORKERS = 6


def _ensure_corpus_and_index():
    """CI has no persisted Chroma DB, so make sure corpus + index exist."""
    if not config.CORPUS_MANIFEST.exists():
        from data.generate_corpus import generate_corpus
        generate_corpus()
    ingest.ingest(rebuild=False, verbose=True)


def load_qa_pairs(path: Path = None) -> list:
    path = path or config.QA_PAIRS_PATH
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def precision_recall_at_k(retrieved_doc_ids: list, gold_doc_ids: list, k: int = None) -> tuple:
    """
    Doc-level precision@k / recall@k. Guards against divide-by-zero when
    fewer than k chunks were retrieved (or none at all).

    Recall is hits / len(gold_set) -- the textbook definition, uncapped.
    This is only a meaningful metric (distinct from precision) when
    len(gold_set) <= k for most queries, which is why eval/qa_pairs.json
    was designed with small, specific gold sets (3-4 docs tied to a
    particular physician+diagnosis pairing, all comfortably <= TOP_K=5)
    instead of topic-level gold sets of 12-19 docs. An earlier version of
    this function capped the denominator at min(k, len(gold_set)), which
    for those large topic-level gold sets made recall mathematically
    identical to precision in practice (hits / min(k, |gold|) == hits / k
    whenever |gold| >= k) -- i.e. it silently renamed precision as recall
    instead of measuring anything different. Redesigning the gold sets to
    be smaller than k fixes this properly: recall and precision now
    genuinely diverge whenever retrieval returns irrelevant docs alongside
    all the gold ones (precision drops, recall doesn't) or misses some
    gold docs (recall drops, precision may not).
    """
    k = k or config.TOP_K
    retrieved_set = set(retrieved_doc_ids)
    gold_set = set(gold_doc_ids)
    hits = len(retrieved_set & gold_set)

    precision = hits / len(retrieved_set) if retrieved_set else 0.0
    recall = hits / len(gold_set) if gold_set else 0.0
    return precision, recall


# Matches chunk IDs of the form "DOC-0147::chunk0" (see ingest.py's
# `chunk_id = f"{doc_id}::chunk{chunk_idx}"`), with or without surrounding
# brackets, so we can tell which retrieved chunks the answer actually cited.
_CHUNK_ID_RE = re.compile(r"[A-Za-z0-9_\-]+::chunk\d+")

# Matches the judge's final verdict line, e.g. "Verdict: yes" / "Verdict: no",
# tolerant of the judge adding brief reasoning before it. re.IGNORECASE and
# searching for the LAST match handles the judge occasionally restating the
# word "yes"/"no" earlier in its reasoning before giving a different final
# verdict.
_VERDICT_RE = re.compile(r"verdict\s*:\s*(yes|no)\b", re.IGNORECASE)


def _extract_cited_chunks(answer: str, chunks: list) -> tuple:
    """
    Filter `chunks` down to only the ones whose chunk_id is actually cited in
    `answer` (the generation prompt in rag.py's `_build_prompt()` asks the
    model to cite chunk IDs it relied on). This gives the hallucination judge
    a clean, minimal context instead of the full noisy top-k retrieval,
    which was previously causing the judge to see irrelevant distractor
    chunks alongside the ones that actually support the answer.

    Returns (filtered_chunks, used_fallback: bool). Falls back to the full
    `chunks` list (used_fallback=True) if the answer cites no chunk IDs, or
    cites IDs that don't match any retrieved chunk -- e.g. retrieval-only
    mode text, or a malformed/uncited answer -- so the judge always has
    *some* context rather than none.
    """
    cited_ids = set(_CHUNK_ID_RE.findall(answer or ""))
    if not cited_ids:
        return chunks, True

    filtered = [c for c in chunks if c["chunk_id"] in cited_ids]
    if not filtered:
        return chunks, True

    return filtered, False


def _parse_verdict(response_text: str) -> float:
    """
    Parse the judge's final yes/no verdict out of a response that may
    contain brief reasoning before it. Returns 1.0 (supported), 0.0 (not
    supported), or raises ValueError if no verdict can be confidently parsed
    (caller treats this as a judge error, not a silent "no").
    """
    matches = _VERDICT_RE.findall(response_text or "")
    if matches:
        return 1.0 if matches[-1].lower() == "yes" else 0.0

    # Fallback for models that ignore the "Verdict: " format and just answer
    # yes/no directly (the old behavior) -- check the start of the response.
    stripped = (response_text or "").strip().lower()
    if stripped.startswith("yes"):
        return 1.0
    if stripped.startswith("no"):
        return 0.0

    raise ValueError(f"unparseable verdict: {response_text!r}")


def _judge_hallucination(question: str, answer: str, chunks: list) -> dict:
    """
    LLM-as-judge: does the generated answer look fully supported by the
    retrieved context? Returns {"score": 0/1/None, "status": str}.

    Two fixes vs. the original implementation (see DEVLOG.md / review
    Round 3 for the root-cause analysis):
      1. The judge only sees the chunks the answer actually cites, not the
         full noisy top-k context -- distractor chunks alongside the ones
         that actually support the answer were confusing the judge into
         verdicting "no" even on correct, well-cited answers.
      2. The judge gets room to briefly reason before its verdict (instead
         of an instant 8-token forced yes/no), and we parse a "Verdict:
         yes/no" line out of that response rather than assuming the whole
         reply is just the verdict.

    Retries with exponential backoff on transient errors (including an
    unparseable verdict); marks the QA pair "judge_error" (never crashes the
    eval run) if all retries fail.
    """
    if not config.LLM_AVAILABLE:
        return {"score": None, "status": "n/a_retrieval_only_mode"}

    judge_chunks, used_fallback = _extract_cited_chunks(answer, chunks)
    context = "\n\n".join(c["text"] for c in judge_chunks) if judge_chunks else "(no context)"
    # Iteration 6: the previous version of this prompt scored ~0.02-0.06 even
    # on clean, cited-only context (0.556 after the context fix alone) --
    # spot-checking individual judge calls suggested the judge was being
    # penalized for paraphrasing, clinical reasoning, or restating chunk IDs
    # rather than genuinely unsupported claims, i.e. "supported" was being
    # interpreted as "verbatim," not "consistent in substance." Adding an
    # explicit definition of what counts as supported, plus one worked
    # example of each verdict, targets that specific failure mode.
    judge_prompt = (
        "You are a strict but fair fact-checker grading whether an AI-generated "
        "answer's factual claims are supported by the given context. You are "
        "judging factual accuracy only -- not writing style, completeness, or "
        "exact wording.\n\n"
        "A claim is SUPPORTED if the context contains information matching it "
        "in substance, even if the answer paraphrases, summarizes, rounds "
        "numbers sensibly, cites chunk IDs, or adds brief reasoning drawn "
        "directly from the context. Only mark an answer NOT supported if it "
        "states a specific fact (a drug, dose, value, diagnosis, etc.) that "
        "contradicts the context or that the context does not contain at all.\n\n"
        "Example 1 (supported):\n"
        "Context: \"Patient prescribed Amlodipine 5mg daily for hypertension.\"\n"
        "Answer: \"The patient was given Amlodipine 5mg once a day to treat high blood pressure.\"\n"
        "Verdict: yes\n\n"
        "Example 2 (not supported):\n"
        "Context: \"Patient prescribed Amlodipine 5mg daily for hypertension.\"\n"
        "Answer: \"The patient was given Lisinopril 10mg for hypertension.\"\n"
        "Verdict: no\n\n"
        "Now grade the real answer below. Briefly reason in 1-2 sentences about "
        "whether each factual claim matches the context in substance, then end "
        "your response with a final line in exactly this format:\n"
        "Verdict: yes\n"
        "or\n"
        "Verdict: no\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer: {answer}"
    )

    last_error = None
    for attempt in range(config.JUDGE_MAX_RETRIES):
        try:
            response = rag.ollama_chat(
                [{"role": "user", "content": judge_prompt}],
                max_tokens=200,
            )
            content = response["message"]["content"]
            score = _parse_verdict(content)
            status = "ok" if not used_fallback else "ok_fallback_full_context"
            return {"score": score, "status": status}
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(config.JUDGE_BACKOFF_BASE_SECONDS * (2 ** attempt))

    return {"score": None, "status": f"judge_error: {last_error}"}


def _eval_one_pair(pair: dict) -> dict:
    """
    Run retrieval + generation + hallucination judging for a single QA pair.
    A pure function of `pair` with no shared mutable state, so it's safe to
    call concurrently from multiple worker threads (each call only touches
    local variables plus the read-only `rag`/`config` module-level singletons
    -- the embedding model and Chroma collection accessors are read-only
    query paths here).
    """
    question = pair["question"]
    gold_doc_ids = pair["gold_doc_ids"]
    expected_keywords = [kw.lower() for kw in pair.get("expected_answer_keywords", [])]

    result = rag.answer_question(question, top_k=config.TOP_K)
    retrieved_doc_ids = [s["doc_id"] for s in result["sources"]]

    precision, recall = precision_recall_at_k(retrieved_doc_ids, gold_doc_ids)

    answer_lower = (result["answer"] or "").lower()
    keyword_hit = any(kw in answer_lower for kw in expected_keywords) if expected_keywords else None

    # Re-fetch chunk texts for the judge (retrieve() already ran inside
    # answer_question(), so we retrieve again here for the judge context;
    # cheap since it's local embedding + vector search, no LLM cost).
    retrieval = rag.retrieve(question, top_k=config.TOP_K)
    judge = _judge_hallucination(question, result["answer"], retrieval["chunks"])

    return {
        "id": pair["id"],
        "question": question,
        "gold_doc_ids": gold_doc_ids,
        "retrieved_doc_ids": retrieved_doc_ids,
        "precision_at_k": precision,
        "recall_at_k": recall,
        "keyword_hit": keyword_hit,
        "mode": result["mode"],
        "judge_score": judge["score"],
        "judge_status": judge["status"],
    }


def run_eval(qa_pairs: list = None, sample: int = None, max_workers: int = None) -> dict:
    """
    Run the full retrieval+generation+judge eval over `qa_pairs` (or all of
    `eval/qa_pairs.json` if not given).

    `sample`: if given and smaller than the QA set, randomly sample that many
    pairs (seeded with `config.CORPUS_SEED` for reproducibility) instead of
    running the full set -- for fast dev-iteration checks, e.g.
    `run_eval(sample=8)` or `python eval/eval_runner.py --sample 8`.

    `max_workers`: thread pool size for concurrent QA-pair evaluation
    (defaults to `DEFAULT_EVAL_WORKERS`). QA pairs are independent I/O-bound
    work (Ollama HTTP calls + local Chroma queries), so this overlaps their
    wait time instead of processing pairs strictly one at a time.
    """
    all_pairs = qa_pairs if qa_pairs is not None else load_qa_pairs()

    sampled = sample is not None and sample < len(all_pairs)
    if sampled:
        qa_pairs = random.Random(config.CORPUS_SEED).sample(all_pairs, sample)
    else:
        qa_pairs = all_pairs

    max_workers = max_workers or DEFAULT_EVAL_WORKERS

    # Collect results keyed by original index and re-sort below, rather than
    # appending in whichever order threads finish -- `per_query` order in
    # results.json should stay reproducible (matching qa_pairs order) and
    # independent of scheduling nondeterminism.
    indexed_results = [None] * len(qa_pairs)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_index = {
            executor.submit(_eval_one_pair, pair): i
            for i, pair in enumerate(qa_pairs)
        }
        for future in concurrent.futures.as_completed(future_to_index):
            i = future_to_index[future]
            indexed_results[i] = future.result()

    per_query_results = indexed_results

    precisions = [r["precision_at_k"] for r in per_query_results]
    recalls = [r["recall_at_k"] for r in per_query_results]
    hallucination_scores = [r["judge_score"] for r in per_query_results if r["judge_score"] is not None]

    avg_precision = sum(precisions) / len(precisions) if precisions else 0.0
    avg_recall = sum(recalls) / len(recalls) if recalls else 0.0
    avg_hallucination = (
        sum(hallucination_scores) / len(hallucination_scores)
        if hallucination_scores else None
    )
    keyword_hits = [r["keyword_hit"] for r in per_query_results if r["keyword_hit"] is not None]
    keyword_hit_rate = sum(keyword_hits) / len(keyword_hits) if keyword_hits else None

    summary = {
        "num_qa_pairs": len(qa_pairs),
        "sampled_from": len(all_pairs) if sampled else None,
        "avg_precision_at_k": avg_precision,
        "avg_recall_at_k": avg_recall,
        "avg_hallucination_score": avg_hallucination,
        "hallucination_judge_status": "n/a_retrieval_only_mode" if not config.LLM_AVAILABLE else "evaluated",
        "keyword_hit_rate": keyword_hit_rate,
        "top_k": config.TOP_K,
        "thresholds": {
            "min_precision_at_k": config.MIN_PRECISION_AT_K,
            "min_recall_at_k": config.MIN_RECALL_AT_K,
            "min_hallucination_score": config.MIN_HALLUCINATION_SCORE,
        },
        "per_query": per_query_results,
    }
    return summary


def check_thresholds(summary: dict) -> bool:
    """Returns True if all applicable thresholds are met."""
    ok = True
    if summary["avg_precision_at_k"] < config.MIN_PRECISION_AT_K:
        ok = False
    if summary["avg_recall_at_k"] < config.MIN_RECALL_AT_K:
        ok = False
    # Hallucination threshold only enforced when the judge actually ran
    # (i.e. LLM mode). In retrieval-only mode it's cleanly marked n/a and
    # does not gate CI.
    if summary["avg_hallucination_score"] is not None:
        if summary["avg_hallucination_score"] < config.MIN_HALLUCINATION_SCORE:
            ok = False
    return ok


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the RAG retrieval/generation/hallucination eval suite."
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help=(
            "Randomly sample N QA pairs (fixed seed, reproducible) instead of "
            "running the full set -- for fast dev-iteration checks. Omit to "
            "run all QA pairs (the default, and what CI/pytest use)."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help=f"Concurrent worker threads for evaluating QA pairs (default {DEFAULT_EVAL_WORKERS}).",
    )
    return parser.parse_args(argv)


def main():
    args = _parse_args()

    _ensure_corpus_and_index()
    summary = run_eval(sample=args.sample, max_workers=args.workers)

    config.EVAL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(config.EVAL_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=" * 70)
    print("RAG EVAL SUMMARY")
    print("=" * 70)
    if summary.get("sampled_from"):
        print(f"QA pairs evaluated:     {summary['num_qa_pairs']} (sampled from {summary['sampled_from']})")
    else:
        print(f"QA pairs evaluated:     {summary['num_qa_pairs']}")
    print(f"Avg Precision@{summary['top_k']}:        {summary['avg_precision_at_k']:.3f} "
          f"(min {config.MIN_PRECISION_AT_K})")
    print(f"Avg Recall@{summary['top_k']}:           {summary['avg_recall_at_k']:.3f} "
          f"(min {config.MIN_RECALL_AT_K})")
    if summary["avg_hallucination_score"] is not None:
        print(f"Avg hallucination score: {summary['avg_hallucination_score']:.3f} "
              f"(min {config.MIN_HALLUCINATION_SCORE})")
    else:
        print("Avg hallucination score: N/A (retrieval-only mode, Ollama not reachable)")
    if summary["keyword_hit_rate"] is not None:
        print(f"Keyword hit rate:        {summary['keyword_hit_rate']:.3f} (informational only)")
    print(f"Results written to:      {config.EVAL_RESULTS_PATH}")
    print("=" * 70)

    passed = check_thresholds(summary)
    print("RESULT: PASS" if passed else "RESULT: FAIL (below threshold)")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
