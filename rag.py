"""
RAG query pipeline: retrieve() + generate() + answer_question().

Generation runs against a local Ollama server (no API key, no external
service, no cost). If Ollama isn't reachable, generate() falls back to a
retrieval-only mode that concatenates the top-k retrieved chunks into a
clearly-labeled answer, so the whole pipeline (and eval suite) remains
runnable even without Ollama running.
"""

import json
import time
import urllib.error
import urllib.request
from functools import lru_cache

import chromadb
from sentence_transformers import SentenceTransformer

import config

SYSTEM_PROMPT = (
    "You are a clinical documentation assistant. Answer the user's question "
    "using ONLY the information contained in the provided context chunks. "
    "If the context does not contain enough information to answer, say so "
    "explicitly rather than guessing. Be concise and factual."
)


@lru_cache(maxsize=1)
def _get_embedding_model():
    return SentenceTransformer(config.EMBEDDING_MODEL_NAME)


@lru_cache(maxsize=1)
def _get_collection():
    client = chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIR)
    return client.get_or_create_collection(
        name=config.CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def retrieve(question: str, top_k: int = None) -> dict:
    """
    Embed `question` and retrieve the top_k most similar chunks from Chroma.

    Returns a dict with:
        chunks: list of {chunk_id, doc_id, text, metadata, distance}
        latency_seconds: float
    """
    top_k = top_k or config.TOP_K

    if question is None or not question.strip():
        return {"chunks": [], "latency_seconds": 0.0, "error": "empty_query"}

    start = time.time()
    model = _get_embedding_model()
    collection = _get_collection()

    query_embedding = model.encode([question], convert_to_numpy=True).tolist()

    # Guard against an empty/uninitialized collection.
    count = collection.count()
    effective_k = min(top_k, count) if count > 0 else 0

    chunks = []
    if effective_k > 0:
        results = collection.query(
            query_embeddings=query_embedding,
            n_results=effective_k,
        )
        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        for chunk_id, text, meta, dist in zip(ids, docs, metas, dists):
            chunks.append({
                "chunk_id": chunk_id,
                "doc_id": meta.get("doc_id"),
                "text": text,
                "metadata": meta,
                "distance": dist,
            })

    latency = time.time() - start
    return {"chunks": chunks, "latency_seconds": latency}


def _build_prompt(question: str, chunks: list) -> str:
    context_blocks = []
    for c in chunks:
        context_blocks.append(f"[{c['chunk_id']}]\n{c['text']}")
    context = "\n\n---\n\n".join(context_blocks) if context_blocks else "(no context retrieved)"
    return (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer using only the context above, and cite chunk IDs you relied on."
    )


def _retrieval_only_answer(question: str, chunks: list) -> str:
    if not chunks:
        return (
            "[RETRIEVAL-ONLY MODE] No relevant chunks were retrieved for this "
            "question, so no answer can be constructed."
        )
    lines = [
        f"[RETRIEVAL-ONLY MODE -- Ollama not reachable at {config.OLLAMA_BASE_URL}, "
        "showing concatenated top retrieved chunks instead of an LLM-generated answer]",
        "",
    ]
    for c in chunks:
        lines.append(f"Source {c['chunk_id']} (doc {c['doc_id']}):")
        lines.append(c["text"])
        lines.append("")
    return "\n".join(lines).strip()


def ollama_chat(messages: list, system: str = None, max_tokens: int = 512, temperature: float = 0.0) -> dict:
    """
    Minimal client for Ollama's local /api/chat endpoint (stdlib-only, no
    extra dependency needed since Ollama has no API key / SDK requirement).

    Returns the parsed JSON response, e.g. {"message": {"content": ...},
    "prompt_eval_count": ..., "eval_count": ...}.
    """
    payload = {
        "model": config.OLLAMA_MODEL,
        "messages": ([{"role": "system", "content": system}] if system else []) + messages,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }
    req = urllib.request.Request(
        f"{config.OLLAMA_BASE_URL}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())


def generate(question: str, chunks: list) -> dict:
    """
    Generate an answer from retrieved chunks.

    Returns dict with:
        answer: str
        mode: "llm" | "retrieval_only"
        latency_seconds: float
        prompt_tokens: int
        completion_tokens: int
        estimated_cost_usd: float
    """
    start = time.time()

    if not config.LLM_AVAILABLE:
        answer = _retrieval_only_answer(question, chunks)
        latency = time.time() - start
        return {
            "answer": answer,
            "mode": "retrieval_only",
            "latency_seconds": latency,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "estimated_cost_usd": 0.0,
        }

    # LLM mode -- local Ollama call, no API key or SDK required.
    try:
        prompt = _build_prompt(question, chunks)
        response = ollama_chat(
            [{"role": "user", "content": prompt}],
            system=SYSTEM_PROMPT,
            max_tokens=1024,
        )
        answer = response["message"]["content"]
        prompt_tokens = response.get("prompt_eval_count", 0)
        completion_tokens = response.get("eval_count", 0)
        latency = time.time() - start
        return {
            "answer": answer,
            "mode": "llm",
            "latency_seconds": latency,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "estimated_cost_usd": 0.0,
        }
    except Exception as exc:  # noqa: BLE001 - fall back gracefully on any API error
        answer = (
            f"[LLM call failed: {exc}. Falling back to retrieval-only answer.]\n\n"
            + _retrieval_only_answer(question, chunks)
        )
        latency = time.time() - start
        return {
            "answer": answer,
            "mode": "retrieval_only_error_fallback",
            "latency_seconds": latency,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "estimated_cost_usd": 0.0,
        }


def answer_question(question: str, top_k: int = None) -> dict:
    """
    End-to-end: retrieve + generate, returning answer, sources, and metadata.

    Handles empty/malformed query strings cleanly (no crash).
    """
    if question is None or not isinstance(question, str) or not question.strip():
        return {
            "question": question,
            "answer": "Please provide a non-empty question.",
            "mode": "invalid_query",
            "sources": [],
            "retrieval_latency_seconds": 0.0,
            "generation_latency_seconds": 0.0,
            "total_latency_seconds": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "estimated_cost_usd": 0.0,
            "hit_rate": 0.0,
        }

    question = question.strip()
    retrieval_result = retrieve(question, top_k=top_k)
    chunks = retrieval_result["chunks"]

    gen_result = generate(question, chunks)

    sources = [
        {"chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "distance": c["distance"]}
        for c in chunks
    ]

    hit_rate = 1.0 if chunks else 0.0

    return {
        "question": question,
        "answer": gen_result["answer"],
        "mode": gen_result["mode"],
        "sources": sources,
        "retrieval_latency_seconds": retrieval_result["latency_seconds"],
        "generation_latency_seconds": gen_result["latency_seconds"],
        "total_latency_seconds": retrieval_result["latency_seconds"] + gen_result["latency_seconds"],
        "prompt_tokens": gen_result["prompt_tokens"],
        "completion_tokens": gen_result["completion_tokens"],
        "estimated_cost_usd": gen_result["estimated_cost_usd"],
        "hit_rate": hit_rate,
    }


if __name__ == "__main__":
    result = answer_question("What medication was prescribed for hypertension?")
    print(f"Mode: {result['mode']}")
    print(f"Answer:\n{result['answer']}\n")
    print(f"Sources: {result['sources']}")
    print(
        f"Retrieval latency: {result['retrieval_latency_seconds']:.3f}s | "
        f"Generation latency: {result['generation_latency_seconds']:.3f}s"
    )
