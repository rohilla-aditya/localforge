"""
Zero-Infra Local Hybrid RAG (`localforge index`, `localforge ask`, `/v1/knowledge/*`).

Uses pure SQLite (FTS5 BM25 lexical search + optional local embedding vectors fused via
Reciprocal Rank Fusion) so developers can ground small open-source models in their private
codebases and notes with zero Docker containers and zero external vector databases.
"""

from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
import struct
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.catalog.registry import localforge_home

logger = logging.getLogger(__name__)

# In-memory cache of unpacked float32 vectors per (db_path, collection) to avoid re-reading SQLite BLOBs.
_VECTOR_CACHE: dict[tuple[str, str], list[tuple[int, tuple[float, ...], float]]] = {}


def _pack_vector(vec: list[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def _unpack_vector(blob: bytes) -> tuple[float, ...]:
    n = len(blob) // 4
    return struct.unpack(f"<{n}f", blob)


def _norm(vec: tuple[float, ...] | list[float]) -> float:
    return math.sqrt(sum(x * x for x in vec))

INDEXABLE_EXTENSIONS = {
    ".py", ".md", ".txt", ".rst", ".js", ".ts", ".tsx", ".jsx",
    ".json", ".yaml", ".yml", ".toml", ".sql", ".go", ".rs",
    ".java", ".kt", ".c", ".cpp", ".h", ".hpp", ".sh", ".html", ".css",
}
SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", ".venv", "venv", "__pycache__",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", "dist", "build", ".next",
    "target", ".idea", ".vscode",
}
MAX_FILE_BYTES = 512 * 1024  # 512 KB per text/code file


def _db_path() -> Path:
    home = localforge_home()
    home.mkdir(parents=True, exist_ok=True)
    return home / "knowledge.db"


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(_db_path())
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            collection TEXT NOT NULL,
            file_path TEXT NOT NULL,
            start_line INTEGER NOT NULL,
            end_line INTEGER NOT NULL,
            content TEXT NOT NULL,
            embedding_json TEXT,
            embedding_blob BLOB,
            indexed_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_chunks_collection ON chunks(collection);
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            content,
            collection UNINDEXED,
            chunk_id UNINDEXED
        );
        """
    )
    # Migrate older knowledge.db tables that lack embedding_blob.
    cols = {r[1] for r in conn.execute("PRAGMA table_info(chunks)").fetchall()}
    if "embedding_blob" not in cols:
        conn.execute("ALTER TABLE chunks ADD COLUMN embedding_blob BLOB")
    return conn


def _sanitize_collection(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]", "-", name.strip()).strip("-")
    if not cleaned:
        raise ValueError("Collection name must be non-empty.")
    return cleaned


def chunk_text_lines(text: str, *, max_chars: int = 1200, overlap_lines: int = 3) -> list[tuple[int, int, str]]:
    """Split text into line-aware overlapping chunks -> `[(start_line, end_line, content), ...]`."""
    lines = text.splitlines()
    if not lines:
        return []

    chunks: list[tuple[int, int, str]] = []
    i = 0
    n = len(lines)
    while i < n:
        start = i
        cur_chars = 0
        buf: list[str] = []
        while i < n:
            line = lines[i]
            if buf and cur_chars + len(line) + 1 > max_chars:
                break
            buf.append(line)
            cur_chars += len(line) + 1
            i += 1
        content = "\n".join(buf).strip()
        if content:
            chunks.append((start + 1, i, content))
        if i >= n:
            break
        i = max(start + 1, i - overlap_lines)
    return chunks


def _iter_indexable_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix.lower() in INDEXABLE_EXTENSIONS else []
    files: list[Path] = []
    for p in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if not p.is_file():
            continue
        if p.suffix.lower() not in INDEXABLE_EXTENSIONS:
            continue
        try:
            if p.stat().st_size > MAX_FILE_BYTES:
                continue
        except OSError:
            continue
        files.append(p)
    return files


async def index_path(
    collection: str,
    path: str | Path,
    *,
    engine=None,
    use_embeddings: bool = True,
    embed_model: str = "embed",
) -> dict[str, Any]:
    """Index a file or directory into a local SQLite FTS5 + vector collection."""
    col = _sanitize_collection(collection)
    root = Path(path).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Path does not exist: {root}")

    files = _iter_indexable_files(root)
    raw_chunks: list[tuple[str, int, int, str]] = []
    for fp in files:
        try:
            text = fp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rel = str(fp.relative_to(root)) if root.is_dir() else fp.name
        for start_line, end_line, content in chunk_text_lines(text):
            raw_chunks.append((rel, start_line, end_line, content))

    embeddings: list[list[float] | None] = [None] * len(raw_chunks)
    embedded_count = 0
    if use_embeddings and engine is not None and raw_chunks:
        try:
            resolved_embed = await engine.resolve_model(embed_model)
            batch_size = 24
            for b in range(0, len(raw_chunks), batch_size):
                batch_texts = [c[3] for c in raw_chunks[b : b + batch_size]]
                vecs = await engine.embed(texts=batch_texts, model=resolved_embed)
                for offset, vec in enumerate(vecs):
                    embeddings[b + offset] = vec
                    embedded_count += 1
        except Exception as e:
            logger.info("Falling back to FTS5 BM25 only for collection '%s' (embeddings unavailable: %s)", col, e)

    now = datetime.now(timezone.utc).isoformat()
    conn = _connect()
    try:
        with conn:
            conn.execute("DELETE FROM chunks WHERE collection = ?", (col,))
            conn.execute("DELETE FROM chunks_fts WHERE collection = ?", (col,))
            for (rel, sl, el, content), vec in zip(raw_chunks, embeddings):
                blob = _pack_vector(vec) if vec is not None else None
                cur = conn.execute(
                    "INSERT INTO chunks(collection, file_path, start_line, end_line, content, embedding_json, embedding_blob, indexed_at) "
                    "VALUES (?, ?, ?, ?, ?, NULL, ?, ?)",
                    (col, rel, sl, el, content, blob, now),
                )
                conn.execute(
                    "INSERT INTO chunks_fts(content, collection, chunk_id) VALUES (?, ?, ?)",
                    (content, col, cur.lastrowid),
                )
    finally:
        conn.close()
    _VECTOR_CACHE.pop((str(_db_path()), col), None)

    return {
        "collection": col,
        "root": str(root),
        "files_indexed": len(files),
        "chunks_indexed": len(raw_chunks),
        "chunks_embedded": embedded_count,
        "mode": "hybrid_fts5_vector" if embedded_count > 0 else "fts5_bm25",
    }


def list_collections() -> list[dict[str, Any]]:
    conn = _connect()
    try:
        rows = conn.execute(
            """
            SELECT collection,
                   COUNT(*) AS chunk_count,
                   COUNT(DISTINCT file_path) AS file_count,
                   SUM(CASE WHEN embedding_blob IS NOT NULL OR embedding_json IS NOT NULL THEN 1 ELSE 0 END) AS embedded_count,
                   MAX(indexed_at) AS updated_at
            FROM chunks
            GROUP BY collection
            ORDER BY updated_at DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def delete_collection(collection: str) -> bool:
    col = _sanitize_collection(collection)
    conn = _connect()
    try:
        with conn:
            cur = conn.execute("DELETE FROM chunks WHERE collection = ?", (col,))
            conn.execute("DELETE FROM chunks_fts WHERE collection = ?", (col,))
            return cur.rowcount > 0
    finally:
        conn.close()
        _VECTOR_CACHE.pop((str(_db_path()), col), None)


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def _fts_query(raw: str) -> str:
    tokens = re.findall(r"[a-zA-Z0-9_]+", raw or "")
    if not tokens:
        return ""
    return " OR ".join(f'"{t}"' for t in tokens[:12])


async def search_collection(
    collection: str,
    query: str,
    *,
    top_k: int = 5,
    engine=None,
    embed_model: str = "embed",
) -> list[dict[str, Any]]:
    """Hybrid SQLite FTS5 BM25 + vector cosine search fused with Reciprocal Rank Fusion."""
    col = _sanitize_collection(collection)
    conn = _connect()
    try:
        # 1. Lexical FTS5 ranking
        fts_ranks: dict[int, int] = {}
        fq = _fts_query(query)
        if fq:
            try:
                rows = conn.execute(
                    "SELECT chunk_id FROM chunks_fts WHERE collection = ? AND chunks_fts MATCH ? "
                    "ORDER BY bm25(chunks_fts) LIMIT ?",
                    (col, fq, max(top_k * 4, 20)),
                ).fetchall()
                for rank, r in enumerate(rows, start=1):
                    fts_ranks[int(r["chunk_id"])] = rank
            except sqlite3.OperationalError:
                pass

        # 2. Vector similarity ranking (packed float32 BLOBs + in-memory per-collection cache)
        vec_ranks: dict[int, int] = {}
        if engine is not None:
            cache_key = (str(_db_path()), col)
            cached_vecs = _VECTOR_CACHE.get(cache_key)
            if cached_vecs is None:
                vec_rows = conn.execute(
                    "SELECT id, embedding_blob, embedding_json FROM chunks "
                    "WHERE collection = ? AND (embedding_blob IS NOT NULL OR embedding_json IS NOT NULL)",
                    (col,),
                ).fetchall()
                loaded: list[tuple[int, tuple[float, ...], float]] = []
                for r in vec_rows:
                    if r["embedding_blob"] is not None:
                        v = _unpack_vector(r["embedding_blob"])
                    else:
                        v = tuple(json.loads(r["embedding_json"]))
                    loaded.append((int(r["id"]), v, _norm(v)))
                _VECTOR_CACHE[cache_key] = loaded
                cached_vecs = loaded

            if cached_vecs:
                try:
                    resolved_embed = await engine.resolve_model(embed_model)
                    q_vecs = await engine.embed(texts=[query], model=resolved_embed)
                    if q_vecs:
                        qv = tuple(q_vecs[0])
                        q_norm = _norm(qv)
                        if q_norm > 0:
                            scored = []
                            for cid, vec, v_norm in cached_vecs:
                                if v_norm > 0 and len(vec) == len(qv):
                                    dot = sum(x * y for x, y in zip(qv, vec))
                                    scored.append((dot / (q_norm * v_norm), cid))
                            scored.sort(reverse=True)
                            for rank, (_, cid) in enumerate(scored[: max(top_k * 4, 20)], start=1):
                                vec_ranks[cid] = rank
                except Exception:
                    pass

        # 3. Reciprocal Rank Fusion (k=60)
        candidate_ids = set(fts_ranks) | set(vec_ranks)
        if not candidate_ids:
            # Fallback to first few chunks if query has no token overlap
            fallback = conn.execute(
                "SELECT id, file_path, start_line, end_line, content FROM chunks WHERE collection = ? LIMIT ?",
                (col, top_k),
            ).fetchall()
            return [
                {
                    "id": int(r["id"]),
                    "source": f"{r['file_path']}#L{r['start_line']}-L{r['end_line']}",
                    "file_path": r["file_path"],
                    "start_line": int(r["start_line"]),
                    "end_line": int(r["end_line"]),
                    "score": 0.0,
                    "content": r["content"],
                }
                for r in fallback
            ]

        fused: list[tuple[float, int]] = []
        for cid in candidate_ids:
            score = 0.0
            if cid in fts_ranks:
                score += 1.0 / (60.0 + fts_ranks[cid])
            if cid in vec_ranks:
                score += 1.0 / (60.0 + vec_ranks[cid])
            fused.append((score, cid))
        fused.sort(reverse=True)
        top_ids = [cid for _, cid in fused[:top_k]]
        score_map = {cid: round(sc, 5) for sc, cid in fused[:top_k]}

        placeholders = ",".join("?" for _ in top_ids)
        rows = conn.execute(
            f"SELECT id, file_path, start_line, end_line, content FROM chunks WHERE id IN ({placeholders})",
            top_ids,
        ).fetchall()
        by_id = {int(r["id"]): r for r in rows}
        return [
            {
                "id": cid,
                "source": f"{by_id[cid]['file_path']}#L{by_id[cid]['start_line']}-L{by_id[cid]['end_line']}",
                "file_path": by_id[cid]["file_path"],
                "start_line": int(by_id[cid]["start_line"]),
                "end_line": int(by_id[cid]["end_line"]),
                "score": score_map[cid],
                "content": by_id[cid]["content"],
            }
            for cid in top_ids
            if cid in by_id
        ]
    finally:
        conn.close()


async def ask_collection(
    engine,
    collection: str,
    question: str,
    *,
    model: str = "auto",
    top_k: int = 5,
    temperature: float = 0.2,
) -> dict[str, Any]:
    """Retrieve grounded chunks from `collection` and answer with inline file/line citations."""
    hits = await search_collection(collection, question, top_k=top_k, engine=engine)
    if not hits:
        raise ValueError(f"Collection '{collection}' has no indexed content. Run `localforge index <path>` first.")

    context_blocks = "\n\n".join(
        f"[{h['source']}]\n{h['content']}" for h in hits
    )
    messages = [
        {
            "role": "system",
            "content": (
                "You answer questions strictly using the provided local files. "
                "Cite sources inline using [path#Lstart-Lend]. If the answer isn't in the context, say so."
            ),
        },
        {
            "role": "user",
            "content": f"Local Context:\n{context_blocks}\n\nQuestion: {question}",
        },
    ]
    resolved = await engine.resolve_model(model, messages=messages)
    result = await engine.chat(model=resolved, messages=messages, temperature=temperature)
    return {
        "collection": collection,
        "model": resolved,
        "answer": result.text,
        "thinking": result.thinking,
        "citations": [h["source"] for h in hits],
        "chunks": hits,
    }
