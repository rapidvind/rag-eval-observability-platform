# RAG Eval & Observability Platform

[![RAG Eval CI](https://github.com/rapidvind/rag-eval-observability-platform/actions/workflows/eval.yml/badge.svg)](https://github.com/rapidvind/rag-eval-observability-platform/actions/workflows/eval.yml)

A self-contained, locally-runnable RAG assistant over a **synthetic** medical-report
corpus, covering three parts of a production LLM system end to end:
retrieval-augmented generation, automated retrieval/hallucination evaluation
(CI-gated), and query-level observability.

> **In short.** A RAG assistant that runs entirely on your own machine (local
> embeddings, local Chroma, local Ollama LLM, no paid APIs), with the parts a
> production LLM system needs beyond prompting: measured retrieval quality,
> an LLM-as-judge hallucination check, and per-query logging of latency and
> token cost. On a 45-question hand-labeled eval set it scores
> **Precision@5 0.564, Recall@5 0.776 and hallucination score 0.778**, all
> above their CI thresholds, and CI fails the build if retrieval quality
> regresses.

## Architecture

```
                    ┌─────────────────────┐
                    │ data/generate_corpus │  seeded synthetic corpus
                    │  .py                 │  (visit notes / labs / discharge)
                    └──────────┬──────────┘
                               │ writes
                               ▼
                    data/corpus/*.txt + manifest.jsonl
                               │
                               ▼
                    ┌─────────────────────┐
                    │      ingest.py       │  chunk -> embed (MiniLM) -> Chroma
                    └──────────┬──────────┘
                               │ persists
                               ▼
                    chroma_db/ (local, on-disk vector store)
                               ▲
                               │ retrieve()
                    ┌──────────┴──────────┐
                    │        rag.py        │  retrieve() + generate() + answer_question()
                    │  (LLM mode or        │
                    │  retrieval-only      │
                    │  fallback)           │
                    └──────────┬──────────┘
                               │ every call logged
                               ▼
                    ┌─────────────────────┐
                    │ observability/       │  SQLite: latency, tokens, cost,
                    │  logger.py            │  hit-rate, retrieved chunk ids
                    └──────────┬──────────┘
                               │ read by
                               ▼
                    observability/dashboard.py  (Streamlit)

                    eval/qa_pairs.json --> eval/eval_runner.py --> eval/results.json
                    (also wrapped by eval/test_eval.py for pytest / CI)
```

## Key design decisions

- **No hosted infra required.** Chroma runs embedded/on-disk (`PersistentClient`),
  embeddings run locally via `sentence-transformers` (`all-MiniLM-L6-v2`, ~80MB,
  CPU-friendly). Nothing to provision, nothing to pay for, to run the retrieval
  half of this project.
- **LLM generation runs locally via Ollama, on by default.** `rag.generate()`
  calls a local Ollama server (`config.OLLAMA_BASE_URL`, default
  `http://localhost:11434`) with `config.OLLAMA_MODEL` (default
  `llama3.2:latest`) -- no API key, no external account, no per-token cost.
  `config.LLM_AVAILABLE` is set by an actual reachability check against
  Ollama's `/api/version` endpoint at import time. If Ollama isn't installed
  or isn't running, `rag.generate()` transparently falls back to a
  **retrieval-only mode**: the answer is the concatenated text of the top-k
  retrieved chunks, clearly labeled `[RETRIEVAL-ONLY MODE ...]`. Every
  downstream consumer (demo, eval, dashboard) handles this mode explicitly
  rather than crashing or silently degrading.
- **Synthetic data only.** All documents, patient names/IDs, diagnoses, and
  medications are generated from templates with a fixed random seed
  (`config.CORPUS_SEED = 42`) -- there is no real or PII medical data anywhere
  in this repo, and the corpus is fully reproducible (`python data/generate_corpus.py`
  always produces byte-identical output).
- **Eval set is anchored to the corpus.** Because generation is seeded, each
  synthetic patient ID maps to exactly one document, so the hand-labeled QA
  set in `eval/qa_pairs.json` (45 pairs) can reference exact gold document IDs
  and stay valid as long as the corpus generator/seed aren't changed.
- **Gold sets are small and specific, not topic-level.** Each QA pair's
  `gold_doc_ids` is scoped to a single physician+diagnosis pairing (3-4
  documents), not "every document about diagnosis X" (which would run
  12-19 docs deep). This keeps every gold set smaller than `TOP_K` (5), so
  recall@k (`hits / len(gold_set)`, uncapped) is a real, distinct metric
  from precision@k (`hits / len(retrieved_set)`) rather than a relabeled
  copy of it -- see the comment on `precision_recall_at_k()` in
  `eval/eval_runner.py` for the full reasoning.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Full LLM mode (answer generation + LLM-as-judge hallucination scoring) is
**on by default** -- no key, export, or sign-up needed. It just requires a
local [Ollama](https://ollama.com) server to be running:

```bash
ollama serve                       # if not already running as a background service
ollama pull llama3.2:latest        # or whichever model you want to use
```

By default the code expects Ollama at `http://localhost:11434` and uses the
`llama3.2:latest` model, both configurable via environment variables (which
`config.py` reads) if you want to point at a different host/port or model:

```bash
export OLLAMA_BASE_URL=http://localhost:11434   # Windows (PowerShell): $env:OLLAMA_BASE_URL="..."
export OLLAMA_MODEL=llama3.2:latest              # Windows (PowerShell): $env:OLLAMA_MODEL="..."
```

If Ollama isn't running or isn't reachable at that URL, everything below
still runs, automatically falling back to retrieval-only mode.

> **Note on reproducibility:** generation and judging both call Ollama with
> `temperature=0.0`, but that does not guarantee bit-identical output
> run-to-run -- llama.cpp-backed Ollama inference is not deterministic at
> temperature 0 (floating-point reduction order can vary across threads), so
> the exact decimal precision@k/recall@k/hallucination figures quoted in this
> README and DEVLOG.md are *this run's numbers*, not bit-reproducible
> constants. Expect small run-to-run drift if you reproduce them yourself.

## Running the demo

```bash
python demo.py
```

This will (idempotently): generate the synthetic corpus if missing, ingest it
into a local Chroma collection if not already indexed, run a handful of sample
questions through the RAG pipeline (printing answers, sources, latency, token/cost
estimates), log each query to `observability/logs.db`, then run the eval suite
and print a metrics summary.

## Running the eval suite (CI-runnable)

```bash
pytest eval/test_eval.py -v
# or, for the JSON report + plain-English summary + process exit code:
python eval/eval_runner.py
```

`eval/eval_runner.py` exits non-zero (and the pytest wrapper fails) if
Precision@k or Recall@k drop below the thresholds in `config.py`. Hallucination
scoring only gates the build when Ollama is reachable and LLM mode is active;
otherwise it is cleanly reported as `N/A (retrieval-only mode)`.

**Latest full run (45 QA pairs, real LLM mode via Ollama, all 5 pytest tests
passing):**

| Metric | Score | Threshold | Result |
|---|---|---|---|
| Precision@5 | 0.564 | 0.5 | PASS |
| Recall@5 | 0.776 | 0.6 | PASS |
| Hallucination score | 0.778 | 0.7 | PASS |

(See the reproducibility note above -- these are this run's numbers, not
bit-reproducible constants; expect small run-to-run drift.)

QA pairs are evaluated concurrently (`concurrent.futures.ThreadPoolExecutor`,
default 6 workers -- see `eval/eval_runner.py`'s `DEFAULT_EVAL_WORKERS`) since
each one is dominated by blocking Ollama HTTP calls rather than CPU work; a
full 45-pair run takes roughly 7.5-9.5 minutes depending on load (vs. ~9.5-10
minutes running strictly serially). For fast dev-iteration feedback instead of
paying that full cost on every change, sample a subset with a fixed seed:

```bash
python eval/eval_runner.py --sample 12   # or any N < 45; ~1-2 minutes
```

## Running the observability dashboard

```bash
streamlit run observability/dashboard.py
```

Populate some data first with `python demo.py` (or run a few ad-hoc questions
via `python rag.py`) so the dashboard has query logs to render. The dashboard
shows: latency over time (retrieval vs. generation, stacked), cumulative
estimated token cost, per-query retrieval hit-rate, a date-range filter, and
an expandable table of recent queries with their retrieved source chunks.

## Repo layout

| Path | Purpose |
|---|---|
| `data/generate_corpus.py` | Seeded synthetic corpus generator |
| `data/corpus/` | Generated `.txt` documents + `manifest.jsonl` (committed) |
| `config.py` | Central config: chunk size/overlap, top-k, model names, thresholds, paths |
| `ingest.py` | Chunking, embedding, Chroma index build/persist (idempotent) |
| `rag.py` | `retrieve()`, `generate()`, `answer_question()` |
| `eval/qa_pairs.json` | 45 hand-labeled QA pairs (question, expected keywords, gold doc IDs) |
| `eval/eval_runner.py` | Precision@k / Recall@k / hallucination-judge scoring, writes `results.json` |
| `eval/test_eval.py` | pytest wrapper enforcing thresholds -- what CI runs |
| `observability/logger.py` | SQLite schema + `log_query()` |
| `observability/dashboard.py` | Streamlit dashboard reading the log DB |
| `demo.py` | One-command end-to-end walkthrough |
| `.github/workflows/eval.yml` | CI: fresh ingestion + eval suite on every push/PR |

## Edge cases handled

- Ollama not reachable at `OLLAMA_BASE_URL` -> retrieval-only mode everywhere, clearly labeled.
- Empty/whitespace-only query strings -> handled without exceptions (`answer_question("")`).
- Fixed seed -> eval labels stay valid against a freshly regenerated corpus.
- Ingestion is idempotent: re-running `python ingest.py` skips work if the
  collection is already populated; `--rebuild` forces a clean re-index.
- Retrieved chunk count < k (e.g., empty/cold collection) -> no divide-by-zero
  in precision/recall (`ingest.py`/`rag.py` guard `n_results` against
  `collection.count()`; `eval_runner.py` guards on empty sets).
- LLM-as-judge failures -> retried with exponential backoff
  (`config.JUDGE_MAX_RETRIES`), and marked `judge_error: <exception>` for that
  QA pair rather than crashing the whole eval run.
- SQLite log grows unbounded over time -> the dashboard has a date-range filter.
- CI has no persisted Chroma DB -> the workflow regenerates the corpus and
  runs ingestion fresh on every run (`--rebuild`).

## Future work (explicitly out of scope this iteration)

- Cloud hosting/deployment, Docker/Kubernetes, a hosted vector DB, or a hosted
  LLM endpoint as an alternative to local Ollama inference.
- Multi-turn conversational memory.
- Auth, multi-tenancy, or a production-grade API layer around `rag.py`.
- Real/PII medical data of any kind.
- Reranking, hybrid (lexical + vector) search, or query rewriting -- would be
  the natural next step to push retrieval precision/recall higher.
- Further hallucination-judge tuning if scores regress again on a different
  model/corpus combination -- the current judge prompt (explicit "supported"
  definition + few-shot examples, filtered to only the chunks the answer
  cites) reliably passes threshold with `llama3.2:latest` on this corpus, but
  hasn't been stress-tested against other local models or a larger QA set.
