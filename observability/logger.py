"""
SQLite-backed observability logging for RAG queries.

Every call to answer_question() in rag.py can be logged here with:
    - timestamp
    - question
    - retrieval latency / generation latency (split out)
    - prompt / completion token counts
    - estimated $ cost
    - retrieval hit-rate flag (did we retrieve at least one chunk?)
    - the retrieved source chunk IDs (JSON-encoded) for dashboard drill-down
"""

import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

SCHEMA = """
CREATE TABLE IF NOT EXISTS query_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    question TEXT NOT NULL,
    mode TEXT NOT NULL,
    answer TEXT NOT NULL,
    retrieval_latency_seconds REAL NOT NULL,
    generation_latency_seconds REAL NOT NULL,
    total_latency_seconds REAL NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    estimated_cost_usd REAL NOT NULL,
    hit_rate REAL NOT NULL,
    sources_json TEXT NOT NULL
);
"""


def get_connection(db_path: str = None) -> sqlite3.Connection:
    db_path = db_path or config.SQLITE_DB_PATH
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute(SCHEMA)
    conn.commit()
    return conn


def log_query(result: dict, db_path: str = None) -> int:
    """
    Persist a single RAG query result (as returned by rag.answer_question())
    to the SQLite log. Returns the inserted row id.
    """
    conn = get_connection(db_path)
    try:
        cursor = conn.execute(
            """
            INSERT INTO query_log (
                timestamp, question, mode, answer,
                retrieval_latency_seconds, generation_latency_seconds, total_latency_seconds,
                prompt_tokens, completion_tokens, estimated_cost_usd, hit_rate, sources_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                result.get("question", ""),
                result.get("mode", "unknown"),
                result.get("answer", ""),
                result.get("retrieval_latency_seconds", 0.0),
                result.get("generation_latency_seconds", 0.0),
                result.get("total_latency_seconds", 0.0),
                result.get("prompt_tokens", 0),
                result.get("completion_tokens", 0),
                result.get("estimated_cost_usd", 0.0),
                result.get("hit_rate", 0.0),
                json.dumps(result.get("sources", [])),
            ),
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def fetch_logs(db_path: str = None, start_date: str = None, end_date: str = None):
    """
    Return all log rows (as list of dicts) optionally filtered by an
    ISO-format date range on `timestamp` (inclusive on both ends).
    """
    conn = get_connection(db_path)
    conn.row_factory = sqlite3.Row
    try:
        query = "SELECT * FROM query_log WHERE 1=1"
        params = []
        if start_date:
            query += " AND timestamp >= ?"
            params.append(start_date)
        if end_date:
            query += " AND timestamp <= ?"
            params.append(end_date)
        query += " ORDER BY timestamp DESC"
        rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


if __name__ == "__main__":
    # Smoke test: log a dummy record and read it back.
    dummy = {
        "question": "test question",
        "mode": "retrieval_only",
        "answer": "test answer",
        "retrieval_latency_seconds": 0.01,
        "generation_latency_seconds": 0.0,
        "total_latency_seconds": 0.01,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "estimated_cost_usd": 0.0,
        "hit_rate": 1.0,
        "sources": [{"chunk_id": "DOC-0000::chunk0", "doc_id": "DOC-0000", "distance": 0.1}],
    }
    row_id = log_query(dummy)
    print(f"Logged row id: {row_id}")
    print(f"Total rows: {len(fetch_logs())}")
