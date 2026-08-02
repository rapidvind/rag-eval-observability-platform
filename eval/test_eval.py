"""
Pytest wrapper around eval/eval_runner.py, asserting metrics meet the
thresholds defined in config.py. This is the file the CI workflow invokes:

    pytest eval/test_eval.py -v

It ensures the corpus + Chroma index exist (building them fresh if not --
CI has no persisted Chroma DB), runs the full eval, and fails the build if
precision/recall/hallucination scores regress below threshold.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from eval.eval_runner import _ensure_corpus_and_index, run_eval  # noqa: E402


@pytest.fixture(scope="module")
def eval_summary():
    _ensure_corpus_and_index()
    summary = run_eval()
    # Persist results so CI can upload/inspect the artifact.
    config.EVAL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(config.EVAL_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def test_qa_set_is_nonempty(eval_summary):
    assert eval_summary["num_qa_pairs"] >= 30


def test_precision_at_k_meets_threshold(eval_summary):
    assert eval_summary["avg_precision_at_k"] >= config.MIN_PRECISION_AT_K, (
        f"Precision@k {eval_summary['avg_precision_at_k']:.3f} fell below "
        f"threshold {config.MIN_PRECISION_AT_K}"
    )


def test_recall_at_k_meets_threshold(eval_summary):
    assert eval_summary["avg_recall_at_k"] >= config.MIN_RECALL_AT_K, (
        f"Recall@k {eval_summary['avg_recall_at_k']:.3f} fell below "
        f"threshold {config.MIN_RECALL_AT_K}"
    )


def test_hallucination_score_meets_threshold_or_is_na(eval_summary):
    """
    In retrieval-only mode (Ollama not reachable), hallucination scoring is
    cleanly skipped and marked N/A rather than failing the build.
    """
    score = eval_summary["avg_hallucination_score"]
    if score is None:
        assert eval_summary["hallucination_judge_status"] == "n/a_retrieval_only_mode"
    else:
        assert score >= config.MIN_HALLUCINATION_SCORE, (
            f"Hallucination score {score:.3f} fell below threshold "
            f"{config.MIN_HALLUCINATION_SCORE}"
        )


def test_no_judge_errors_when_llm_available(eval_summary):
    """If LLM mode is on, the judge should not be silently erroring on every pair."""
    if not config.LLM_AVAILABLE:
        pytest.skip("Retrieval-only mode -- judge not invoked.")
    error_count = sum(
        1 for r in eval_summary["per_query"] if r["judge_status"].startswith("judge_error")
    )
    assert error_count < len(eval_summary["per_query"]), "Judge errored on every single QA pair."
