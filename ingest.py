"""
Ingestion pipeline: chunk synthetic corpus documents, embed with
sentence-transformers, and persist into a local Chroma collection.

Run:
    python ingest.py            # skip if collection already populated
    python ingest.py --rebuild  # drop and recreate the collection
"""

import argparse
import json
import sys
import time
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

import config


def load_manifest(manifest_path: Path = None) -> list:
    manifest_path = manifest_path or config.CORPUS_MANIFEST
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Corpus manifest not found at {manifest_path}. "
            f"Run `python data/generate_corpus.py` first."
        )
    records = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def chunk_text(text: str, chunk_size: int = None, overlap: int = None) -> list:
    """Fixed-size character chunking with overlap. Returns list of str chunks."""
    chunk_size = chunk_size or config.CHUNK_SIZE_CHARS
    overlap = overlap if overlap is not None else config.CHUNK_OVERLAP_CHARS
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    step = chunk_size - overlap
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == n:
            break
        start += step
    return chunks


def get_chroma_client():
    return chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIR)


def get_or_create_collection(client, rebuild: bool = False):
    existing = [c.name for c in client.list_collections()]
    if rebuild and config.CHROMA_COLLECTION_NAME in existing:
        client.delete_collection(config.CHROMA_COLLECTION_NAME)
        existing.remove(config.CHROMA_COLLECTION_NAME)
    collection = client.get_or_create_collection(
        name=config.CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    return collection, (config.CHROMA_COLLECTION_NAME in existing)


def ingest(rebuild: bool = False, corpus_dir: Path = None, verbose: bool = True) -> dict:
    corpus_dir = corpus_dir or config.CORPUS_DIR
    manifest_path = corpus_dir / "manifest.jsonl"
    manifest = load_manifest(manifest_path)

    client = get_chroma_client()
    collection, already_existed = get_or_create_collection(client, rebuild=rebuild)

    if already_existed and not rebuild and collection.count() > 0:
        if verbose:
            print(
                f"Collection '{config.CHROMA_COLLECTION_NAME}' already has "
                f"{collection.count()} chunks. Skipping ingestion "
                f"(use --rebuild to force)."
            )
        return {"status": "skipped", "chunk_count": collection.count()}

    model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)

    all_ids, all_docs, all_metas = [], [], []
    for rec in manifest:
        file_path = corpus_dir / rec["filename"]
        text = file_path.read_text(encoding="utf-8")
        chunks = chunk_text(text)
        for chunk_idx, chunk in enumerate(chunks):
            chunk_id = f"{rec['doc_id']}::chunk{chunk_idx}"
            all_ids.append(chunk_id)
            all_docs.append(chunk)
            meta = {k: v for k, v in rec.items() if k != "filename"}
            meta["chunk_index"] = chunk_idx
            all_metas.append(meta)

    if not all_ids:
        if verbose:
            print("No chunks produced from corpus -- nothing to ingest.")
        return {"status": "empty", "chunk_count": 0}

    start = time.time()
    embeddings = model.encode(all_docs, show_progress_bar=verbose, convert_to_numpy=True).tolist()
    elapsed = time.time() - start

    # Chroma add() has practical batch limits; batch in chunks of 500.
    batch_size = 500
    for i in range(0, len(all_ids), batch_size):
        collection.add(
            ids=all_ids[i:i + batch_size],
            documents=all_docs[i:i + batch_size],
            embeddings=embeddings[i:i + batch_size],
            metadatas=all_metas[i:i + batch_size],
        )

    if verbose:
        print(
            f"Ingested {len(all_ids)} chunks from {len(manifest)} documents "
            f"in {elapsed:.2f}s (embedding time)."
        )

    return {"status": "ingested", "chunk_count": len(all_ids), "doc_count": len(manifest)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest synthetic corpus into Chroma.")
    parser.add_argument(
        "--rebuild", action="store_true",
        help="Drop and recreate the collection instead of skipping if it exists.",
    )
    args = parser.parse_args()

    if not config.CORPUS_MANIFEST.exists():
        print("Corpus manifest missing -- generating synthetic corpus first...")
        sys.path.insert(0, str(Path(__file__).resolve().parent / "data"))
        from data.generate_corpus import generate_corpus
        generate_corpus()

    result = ingest(rebuild=args.rebuild)
    print(json.dumps(result, indent=2))
