"""RAG pipeline backed by Postgres + pgvector.

Supports:
- Markdown section chunking of HR/IT policy docs in docs/
- OpenAI embeddings (text-embedding-3-small, 1536-dim) when OPENAI_API_KEY is configured
- Deterministic local hashed-token 1536-dim embeddings as an offline fallback
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.config import get_settings

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in", "for", "on", "with",
    "at", "by", "from", "as", "into", "about", "what", "how", "many", "much", "can", "i", "my",
    "our", "do", "does", "we", "me", "and", "or", "if", "this", "that", "it", "any", "get",
}


@dataclass
class PolicyChunk:
    doc_name: str
    doc_title: str
    section: str
    category: str
    content: str


def _detect_category(doc_name: str) -> str:
    return "IT" if doc_name.lower().startswith("it_") else "HR"


def chunk_markdown_file(path: Path) -> list[PolicyChunk]:
    """Split a policy markdown file into section-level chunks preserving doc title & heading."""
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    doc_title = path.stem.replace("_", " ").title()
    for line in lines:
        if line.startswith("# "):
            doc_title = line[2:].strip()
            break

    category = _detect_category(path.name)
    chunks: list[PolicyChunk] = []
    current_section = "Overview"
    buffer: list[str] = []

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if text:
            chunks.append(
                PolicyChunk(
                    doc_name=path.name,
                    doc_title=doc_title,
                    section=current_section,
                    category=category,
                    content=text,
                )
            )

    for line in lines:
        if line.startswith("# "):
            continue
        if line.startswith("## "):
            flush()
            current_section = line[3:].strip()
            buffer = []
        else:
            buffer.append(line)
    flush()
    return chunks


def load_all_policy_chunks(docs_dir: Path | None = None) -> list[PolicyChunk]:
    settings = get_settings()
    target = docs_dir or settings.docs_dir
    chunks: list[PolicyChunk] = []
    for path in sorted(target.glob("*.md")):
        chunks.extend(chunk_markdown_file(path))
    return chunks


def _use_openai_embeddings() -> bool:
    settings = get_settings()
    if settings.embedding_provider == "local":
        return False
    if settings.embedding_provider == "openai":
        return True
    return settings.has_openai_key


def _local_hash_embedding(text: str, dim: int = 1536) -> list[float]:
    """Deterministic normalized hashed unigram+bigram embedding for offline pgvector demos."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]
    if not tokens:
        return vec.tolist()

    features = list(tokens)
    features.extend(f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1))
    for feat in features:
        digest = hashlib.sha256(feat.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vec[idx] += sign

    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec.tolist()


def embed_texts(texts: list[str]) -> tuple[list[list[float]], str]:
    """Embed a batch of texts. Returns (vectors, provider_used)."""
    settings = get_settings()
    if _use_openai_embeddings():
        from openai import OpenAI

        client = OpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
        )
        resp = client.embeddings.create(
            model=settings.embedding_model,
            input=texts,
        )
        return [item.embedding for item in resp.data], "openai"

    return [_local_hash_embedding(t, settings.embedding_dim) for t in texts], "local"


def _vector_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def ingest_policies(docs_dir: Path | None = None) -> dict[str, Any]:
    """Re-index all markdown files from docs/ into Postgres pgvector."""
    settings = get_settings()
    chunks = load_all_policy_chunks(docs_dir)
    if not chunks:
        return {"ingested": 0, "provider": "none", "docs": []}

    texts_to_embed = [f"{c.doc_title} - {c.section}\n{c.content}" for c in chunks]
    vectors, provider = embed_texts(texts_to_embed)

    import psycopg

    with psycopg.connect(settings.database_url) as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM policy_chunks")
        for chunk, vec in zip(chunks, vectors):
            cur.execute(
                """
                INSERT INTO policy_chunks (doc_name, doc_title, section, category, content, embedding)
                VALUES (%s, %s, %s, %s, %s, %s::vector)
                """,
                (
                    chunk.doc_name,
                    chunk.doc_title,
                    chunk.section,
                    chunk.category,
                    chunk.content,
                    _vector_literal(vec),
                ),
            )
        conn.commit()

    return {
        "ingested": len(chunks),
        "provider": provider,
        "docs": sorted({c.doc_name for c in chunks}),
    }


SYNONYMS = {
    "wfh": "remote",
    "pto": "leave",
    "vacation": "leave",
    "leaves": "leave",
    "days": "day",
    "holidays": "holiday",
    "expenses": "expense",
    "reimbursed": "reimburse",
    "reimbursement": "reimburse",
    "laptops": "laptop",
    "macbook": "laptop",
    "thinkpad": "laptop",
    "passwords": "password",
    "passphrases": "passphrase",
    "2fa": "mfa",
    "broadband": "internet",
    "carry": "carryover",
    "damaged": "damage",
    "broken": "damage",
    "stolen": "theft",
    "steal": "theft",
    "working": "work",
    "hours": "hour",
    "tickets": "ticket",
    "stipends": "stipend",
    "allowances": "allowance",
    "receipts": "receipt",
    "meals": "meal",
    "hotels": "hotel",
    "devices": "device",
    "assets": "asset",
    "monitors": "monitor",
    "phish": "phishing",
}


def _normalize_token(tok: str) -> str:
    t = tok.lower()
    if t in SYNONYMS:
        return SYNONYMS[t]
    for suffix in ("ing", "ed", "es", "s"):
        if len(t) > 4 and t.endswith(suffix):
            base = t[: -len(suffix)]
            return SYNONYMS.get(base, base)
    return t


def _keyword_overlap_stats(query: str, text: str) -> tuple[int, float]:
    generic = STOPWORDS | {"acme", "corp", "company", "policy", "policies", "rules", "rule", "must", "quickly"}
    q_tokens = {
        _normalize_token(t)
        for t in TOKEN_RE.findall(query.lower())
        if t not in generic and len(t) > 2
    }
    if not q_tokens:
        return 0, 0.0
    t_tokens = {
        _normalize_token(t)
        for t in TOKEN_RE.findall(text.lower())
        if t not in generic and len(t) > 2
    }
    matched = len(q_tokens & t_tokens)
    return matched, matched / len(q_tokens)


def search_policies(query: str, top_k: int | None = None) -> list[dict[str, Any]]:
    """Retrieve the most relevant HR/IT policy chunks using pgvector cosine similarity."""
    settings = get_settings()
    k = top_k or settings.rag_top_k
    vecs, provider = embed_texts([query])
    q_vec = _vector_literal(vecs[0])
    fetch_k = k if provider == "openai" else 50

    sql = """
        SELECT
            doc_name,
            doc_title,
            section,
            category,
            content,
            1 - (embedding <=> %s::vector) AS similarity
        FROM policy_chunks
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    """
    import psycopg
    from psycopg.rows import dict_row

    with psycopg.connect(settings.database_url, row_factory=dict_row) as conn, conn.cursor() as cur:
        cur.execute(sql, (q_vec, q_vec, fetch_k))
        rows = cur.fetchall()

    results: list[dict[str, Any]] = []
    min_sim = settings.rag_min_similarity if provider == "openai" else 0.03
    candidates: list[tuple[float, dict[str, Any]]] = []
    for row in rows:
        sim = float(row["similarity"])
        coverage = 0.0
        if provider == "local":
            matched, coverage = _keyword_overlap_stats(query, f"{row['section']} {row['content']}")
            # Require at least 2 distinct domain terms and meaningful query coverage
            # so unanswerable policy questions (e.g. sabbatical / Mars relocation) are rejected.
            if matched < 2 or coverage < 0.28:
                continue
        if sim < min_sim:
            continue
        score = sim if provider == "openai" else (0.55 * coverage + 0.45 * sim)
        candidates.append(
            (
                score,
                {
                    "doc_name": row["doc_name"],
                    "doc_title": row["doc_title"],
                    "section": row["section"],
                    "category": row["category"],
                    "content": row["content"],
                    "similarity": round(sim, 3),
                    "source": f"{row['doc_title']} › {row['section']} ({row['doc_name']})",
                },
            )
        )
    if provider == "local":
        candidates.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in candidates[:k]]
