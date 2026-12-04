"""Persistent SQLite-backed vector store for synthetic MLOps runbooks.

Stores runbooks alongside deterministic normalized feature-hashed embeddings in
SQLite so retrieval persists across process restarts with zero external setup.
When ``VERTEX_AI_SEARCH_DATASTORE_ID`` is set in GCP, can be swapped or augmented
with Vertex AI Search.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
from typing import Any

from clusterguard.data.synthetic_fixtures import SYNTHETIC_RUNBOOKS

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_EMBEDDING_DIM = 128


def _compute_embedding(text: str, dim: int = _EMBEDDING_DIM) -> list[float]:
    """Computes a normalized deterministic bag-of-ngrams embedding vector."""
    tokens = _TOKEN_RE.findall(text.lower())
    vec = [0.0] * dim
    if not tokens:
        return vec

    features = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    for feature in features:
        digest = hashlib.sha256(feature.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vec[bucket] += sign

    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        vec = [v / norm for v in vec]
    return vec


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return max(0.0, min(1.0, (dot + 1.0) / 2.0))


class PersistentRunbookVectorStore:
    """SQLite-backed persistent vector store for MLOps FinOps & MFU runbooks."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._seed_if_empty()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runbooks (
                    runbook_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    category TEXT NOT NULL,
                    keywords_json TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    steps_json TEXT NOT NULL,
                    embedding_json TEXT NOT NULL
                )
                """
            )

    def _seed_if_empty(self) -> None:
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM runbooks").fetchone()[0]
            if count > 0:
                return
            for rb in SYNTHETIC_RUNBOOKS:
                searchable_text = " ".join(
                    [
                        rb["title"],
                        rb["category"],
                        " ".join(rb["keywords"]),
                        rb["summary"],
                        " ".join(rb["recommended_steps"]),
                    ]
                )
                embedding = _compute_embedding(searchable_text)
                conn.execute(
                    """
                    INSERT OR REPLACE INTO runbooks (
                        runbook_id, title, category, keywords_json,
                        summary, steps_json, embedding_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rb["runbook_id"],
                        rb["title"],
                        rb["category"],
                        json.dumps(rb["keywords"]),
                        rb["summary"],
                        json.dumps(rb["recommended_steps"]),
                        json.dumps(embedding),
                    ),
                )

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Retrieves the top-k most relevant runbooks using hybrid vector + keyword scoring."""
        query_vec = _compute_embedding(query)
        query_tokens = set(_TOKEN_RE.findall(query.lower()))

        scored: list[tuple[float, dict[str, Any]]] = []
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM runbooks").fetchall()

        for row in rows:
            doc_vec = json.loads(row["embedding_json"])
            keywords = json.loads(row["keywords_json"])
            keyword_tokens = set(_TOKEN_RE.findall(" ".join(keywords).lower()))
            overlap = (
                len(query_tokens & keyword_tokens) / max(1, len(query_tokens))
                if query_tokens
                else 0.0
            )
            vec_sim = _cosine_similarity(query_vec, doc_vec)
            score = round(min(1.0, 0.55 * vec_sim + 0.45 * overlap), 4)
            scored.append(
                (
                    score,
                    {
                        "runbook_id": row["runbook_id"],
                        "title": row["title"],
                        "category": row["category"],
                        "relevance_score": score,
                        "summary": row["summary"],
                        "recommended_steps": json.loads(row["steps_json"]),
                    },
                )
            )

        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored[:top_k]]
