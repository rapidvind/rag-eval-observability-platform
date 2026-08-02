# DEVLOG

## 2026-08-02 -- Initial build

- Generated project spec via planner agent: RAG Eval & Observability Platform,
  a portfolio artifact demonstrating RAG + automated eval + observability over
  a synthetic medical-report corpus.
- Implemented full pipeline:
  - `data/generate_corpus.py`: seeded synthetic corpus generator (220 docs:
    visit notes / lab summaries / discharge summaries across 15 diagnosis
    profiles with matched symptoms/medications/labs).
  - `ingest.py`: fixed-size chunking with overlap, `all-MiniLM-L6-v2`
    embeddings, idempotent Chroma persistence.
  - `rag.py`: `retrieve()` / `generate()` / `answer_question()`, with a
    transparent retrieval-only fallback when `OPENAI_API_KEY` is unset.
  - `eval/qa_pairs.json`: 45 hand-labeled QA pairs derived programmatically
    from the generated corpus (each synthetic patient ID maps to exactly one
    document, giving unambiguous gold doc IDs).
  - `eval/eval_runner.py` + `eval/test_eval.py`: precision@k / recall@k /
    LLM-as-judge hallucination scoring, threshold-gated, CI-runnable.
  - `observability/logger.py` + `observability/dashboard.py`: SQLite query
    log + Streamlit dashboard (latency, cost, hit-rate, date filter, chunk
    drill-down).
  - `demo.py`: one-command end-to-end walkthrough.
  - `.github/workflows/eval.yml`: CI job, fresh ingestion + pytest on every push/PR.
- Environment check at build time: no `OPENAI_API_KEY` was set locally, so the
  smoke test below exercised the retrieval-only code path throughout.
- Smoke test performed: generated corpus, ran ingestion (fresh index build),
  ran `rag.answer_question()` directly, ran the full eval suite via
  `eval/eval_runner.py`. See build report for exact results and any threshold
  tuning notes.

## 2026-08-02 -- Code review fixes

- **Fixed mislabeled recall@k metric.** The original `eval/qa_pairs.json` used
  topic-level gold sets (e.g. "all 15 documents about Acute Bronchitis") while
  `TOP_K=5`. `precision_recall_at_k()` capped the recall denominator at
  `min(k, len(gold_set))`, which for every QA pair collapsed to `k` itself --
  making recall mathematically identical to precision whenever the retrieved
  set had no duplicate-doc dedup effects. That's a real bug, not just a naming
  nit: it silently relabeled precision as recall.
  - Redesigned `eval/qa_pairs.json` (45 QA pairs) so each `gold_doc_ids` is
    scoped to a specific physician+diagnosis pairing (3-4 documents each,
    computed directly from `data/corpus/manifest.jsonl`), keeping every gold
    set smaller than `TOP_K`.
  - Removed the `min(k, len(gold_set))` cap in `eval/eval_runner.py`; recall
    is now the textbook `hits / len(gold_set)`, uncapped.
  - Re-ran ingestion (`--rebuild`), `eval/eval_runner.py`, the full pytest
    suite, and `demo.py`. New numbers: **Precision@5 = 0.571, Recall@5 =
    0.783** -- genuinely distinct now (40/45 QA pairs have precision != recall,
    vs. 0 before the fix). Both still clear `config.MIN_PRECISION_AT_K` (0.5)
    and `config.MIN_RECALL_AT_K` (0.6), so no threshold changes were needed.
- **Added `.gitignore`.** No git repo existed yet in this output folder;
  initialized one and added a `.gitignore` covering `.venv/`, `__pycache__/`,
  `*.pyc`, `.pytest_cache/`, `chroma_db/`, `observability/logs.db`, and
  `eval/results.json` (a regenerated artifact -- CI generates it fresh every
  run and uploads it as a workflow artifact, it's never referenced as a
  checked-in file). Verified with `git status` that none of these paths show
  up as trackable.
- **Fixed QA-pair-count doc drift.** README.md and DEVLOG.md said "46
  hand-labeled QA pairs"; the actual file (both before and after the gold-set
  redesign) has 45. Updated both docs to say 45.

## 2026-08-02 -- Migrated to local Ollama (no hosted API)

- The project originally called the OpenAI API, gated on `OPENAI_API_KEY`,
  which was never configured -- it always silently ran in retrieval-only
  mode. Per an explicit user decision, the hosted-API idea (OpenAI or
  Anthropic) was dropped entirely in favor of a local Ollama install: no API
  key, no external account, no per-token cost.
- Audited and verified the Ollama migration across `config.py`, `rag.py`,
  `eval/eval_runner.py`, `demo.py`, `eval/test_eval.py`, `requirements.txt`,
  `observability/logger.py`, and `observability/dashboard.py`:
  - `config.LLM_AVAILABLE` now comes from a live reachability check
    (`_ollama_reachable()`) against Ollama's `/api/version` endpoint, not an
    API key. `OLLAMA_BASE_URL` (default `http://localhost:11434`) and
    `OLLAMA_MODEL` (default `llama3.2:latest`) are both env-configurable.
  - `rag.ollama_chat()` is a stdlib-only client (`urllib.request`) against
    `/api/chat`; `generate()` and the hallucination judge both call it and
    fall back to retrieval-only mode (with clear labeling) on any failure,
    with retry/backoff on the judge path.
  - No SDK dependency needed -- `requirements.txt` has no `openai`/`anthropic`.
  - Found and fixed one stale leftover: `eval/eval_runner.py`'s summary
    printout still said `N/A (retrieval-only mode, no OPENAI_API_KEY)`;
    corrected to reference Ollama reachability instead. Grepped the whole
    project for `openai|anthropic` (case-insensitive) and confirmed no other
    references remain in any runtime file.
  - Updated README.md throughout (setup instructions, edge cases, design
    decisions, future-work list) to describe the real Ollama-based behavior
    instead of the old API-key model.
- Ran the full pipeline for real against a live local Ollama server
  (confirmed reachable, `llama3.2:latest` installed) to prove real
  generation + judging, not the retrieval-only fallback:
  - `python demo.py`: all 4 real sample questions returned `mode: "llm"`
    (the 5th is an intentional empty-string edge case, `mode:
    "invalid_query"`), with real generation latency (6-22s/question on CPU)
    and non-zero token counts.
  - Eval suite (45 QA pairs, real LLM mode): **Precision@5 = 0.569** (min
    0.5, PASS), **Recall@5 = 0.783** (min 0.6, PASS), **hallucination score
    = 0.022** (min 0.7, FAIL) -- `hallucination_judge_status: "evaluated"`
    (not `n/a`), `judge_status: "ok"` on every QA pair (no judge errors), so
    the judge genuinely ran via Ollama; it just verdicts "no" (not
    "supported") on nearly every answer, including ones with correct
    keyword hits. This looks like a real limitation of using a small local
    model (`llama3.2:latest`) as both generator and judge, not a code bug --
    worth a follow-up look with a stronger/dedicated judge model.
  - `pytest eval/test_eval.py -v`: see build report for the exact pass/fail
    tally against real LLM mode.
- Removed the now-obsolete "wire `OPENAI_API_KEY` secret" / "add an Ollama
  fallback" follow-up ideas from the list below -- both are superseded by
  this migration.

## 2026-08-02 -- Hallucination gate fixed, judge context bug root-caused and closed

Summary of the full Ollama-migration arc across four iterations (3-6), from
"judge technically runs" to "judge gate genuinely passes":

- **Iteration 3 (migration audit):** verified the hand-edited OpenAI-to-Ollama
  migration was structurally sound (reachability check, stdlib HTTP client,
  graceful fallback, retries) and fixed one stale leftover message. First real
  end-to-end run against live Ollama confirmed `mode: "llm"` on real queries,
  but the hallucination gate scored **0.022** against a 0.7 threshold --
  initially assumed to be a "small model, weak judge" limitation.
- **Reviewer root-caused it (Round 3 review):** ran the judge live and proved
  it wasn't a model-capability ceiling -- both `llama3.2:latest` and the
  larger `llama3:latest` judged correctly and consistently (3/3 "yes") once
  given only the 1-2 sentences that actually supported a claim, instead of
  the full noisy 5-chunk retrieval context (`TOP_K=5` vs. 3-4-doc gold sets,
  so the judge was seeing irrelevant distractor chunks alongside the real
  support). Also flagged a stale `OPENAI_API_KEY` reference left in
  `.github/workflows/eval.yml` and a reproducibility caveat worth documenting
  (`temperature=0.0` isn't bit-reproducible on Ollama).
- **Iteration 4 (context fix):** `_judge_hallucination()` now extracts the
  chunk IDs the generated answer actually cites (regex against the
  `DOC-xxxx::chunkN` format) and filters the judge's context down to just
  those, falling back to full context only when no citation matches. Also
  gave the judge room to reason (`max_tokens` 8 -> 200) with a parsed
  "Verdict: yes/no" line instead of forcing an instant unreasoned answer.
  Result: **0.022 -> 0.556** -- a real, large improvement, but still short of
  the 0.7 threshold on a full 45-pair run (confirmed via both
  `eval/eval_runner.py` and `pytest eval/test_eval.py -v`, zero judge errors
  either way). Also cleaned up the stale `eval.yml` CI comment/env block and
  added the reproducibility caveat to README.md.
- **Iteration 5 (verification speed, not accuracy):** full 45-pair eval runs
  make ~90 sequential Ollama calls and had been run 4+ times across
  iterations at ~9.5-10 minutes each -- a real bottleneck for iterating on
  the judge fix. Parallelized `run_eval()` with a `ThreadPoolExecutor`
  (`DEFAULT_EVAL_WORKERS = 6`; QA pairs are independent, I/O-bound work, and
  results are collected index-keyed and re-sorted so `per_query` order stays
  reproducible regardless of thread completion order) and added a
  `--sample N` flag (fixed-seed random subset) for fast dev-iteration checks
  without paying the full-suite cost every time. Full-suite wall-clock:
  ~9.5min -> ~7.5min (modest gain -- Ollama itself serializes generation on
  one GPU, so the win is mostly in overlapping retrieval/HTTP overhead, not
  the LLM calls themselves). No correctness regression: precision/recall/
  hallucination scores matched the iteration-4 numbers within normal
  run-to-run drift.
- **Iteration 6 (prompt refinement, using --sample for fast feedback):**
  spot-checking judge calls suggested "supported" was effectively being
  interpreted as "verbatim match" rather than "consistent in substance" --
  the judge was penalizing correct paraphrasing, chunk-ID citations, and
  reasoning drawn directly from context. Rewrote the judge prompt with an
  explicit definition of what counts as SUPPORTED vs. NOT SUPPORTED plus one
  worked few-shot example of each verdict (judge model unchanged,
  `llama3.2:latest`, no model swap needed). `--sample 12` scored **0.750**,
  `--sample 15` (different subset) scored **0.800** -- both comfortably clear
  0.7, so iteration stopped there per the time-box. **Full 45-pair
  confirmation (the one official run): Precision@5 = 0.564 (PASS), Recall@5
  = 0.776 (PASS), hallucination = 0.778 (PASS) -- `pytest eval/test_eval.py
  -v`: 5 passed, 0 failed.** First fully green run of the whole suite since
  the Ollama migration began.

## Next steps / ideas for a follow-up session

- Add hybrid (BM25 + vector) retrieval and compare precision/recall against
  the current dense-only baseline.
- Stress-test the hallucination judge prompt against a different local model
  or a larger/different QA set to confirm the fix generalizes beyond
  `llama3.2:latest` on this specific corpus.
