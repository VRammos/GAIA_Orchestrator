from __future__ import annotations

import argparse
from array import array
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any, Literal, Sequence

import httpx

DEFAULT_DB_PATH = Path(
    os.environ.get(
        "ELEUTHIA_DB_PATH",
        str(Path(__file__).resolve().parent / "memory" / "eleuthia.db"),
    )
)
DEFAULT_BASE_URL = os.environ.get("LM_BASE_URL", "http://localhost:1235")
EMBED_MODEL_KEY = "text-embedding-embeddinggemma-2-artemis"
QUERY_PREFIX = "task: search result | query: "
MAX_EMBED_CHARS = 6_000
VALID_TRUSTS: frozenset[str] = frozenset(("verified", "draft", "fact", "artifact"))
TrustLevel = Literal["verified", "draft", "fact", "artifact"]

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_MAX_FTS_TOKENS = 24

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    key TEXT UNIQUE,
    namespace TEXT NOT NULL,
    source_agent TEXT NOT NULL,
    target_agent TEXT,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    trust TEXT NOT NULL CHECK (trust IN ('verified', 'draft', 'fact', 'artifact')),
    session_id TEXT,
    meta_json TEXT NOT NULL DEFAULT '{}',
    embed_model TEXT,
    embed_dims INTEGER,
    embedding BLOB,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    expires_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_entries_ns ON entries(namespace);
CREATE INDEX IF NOT EXISTS idx_entries_target ON entries(target_agent);
CREATE INDEX IF NOT EXISTS idx_entries_trust ON entries(trust);
CREATE INDEX IF NOT EXISTS idx_entries_expires ON entries(expires_at);
CREATE INDEX IF NOT EXISTS idx_entries_sha ON entries(content_sha256);

CREATE VIRTUAL TABLE IF NOT EXISTS entries_fts USING fts5(
    key,
    title,
    content,
    namespace,
    source_agent,
    content='entries',
    content_rowid='id',
    tokenize="unicode61 tokenchars '_'"
);

CREATE TRIGGER IF NOT EXISTS entries_ai AFTER INSERT ON entries BEGIN
    INSERT INTO entries_fts(rowid, key, title, content, namespace, source_agent)
    VALUES (
        new.id,
        COALESCE(new.key, ''),
        new.title,
        new.content,
        new.namespace,
        new.source_agent
    );
END;

CREATE TRIGGER IF NOT EXISTS entries_ad AFTER DELETE ON entries BEGIN
    INSERT INTO entries_fts(entries_fts, rowid, key, title, content, namespace, source_agent)
    VALUES (
        'delete',
        old.id,
        COALESCE(old.key, ''),
        old.title,
        old.content,
        old.namespace,
        old.source_agent
    );
END;

CREATE TRIGGER IF NOT EXISTS entries_au
AFTER UPDATE OF key, title, content, namespace, source_agent ON entries BEGIN
    INSERT INTO entries_fts(entries_fts, rowid, key, title, content, namespace, source_agent)
    VALUES (
        'delete',
        old.id,
        COALESCE(old.key, ''),
        old.title,
        old.content,
        old.namespace,
        old.source_agent
    );
    INSERT INTO entries_fts(rowid, key, title, content, namespace, source_agent)
    VALUES (
        new.id,
        COALESCE(new.key, ''),
        new.title,
        new.content,
        new.namespace,
        new.source_agent
    );
END;
"""


@dataclass(frozen=True)
class MemoryEntry:
    id: int
    key: str | None
    namespace: str
    source_agent: str
    target_agent: str | None
    title: str
    content: str
    content_sha256: str
    trust: str
    session_id: str | None
    meta: dict[str, Any]
    embed_model: str | None
    embed_dims: int | None
    created_at: str
    updated_at: str
    expires_at: str | None


@dataclass(frozen=True)
class MemoryHit:
    entry: MemoryEntry
    rrf_score: float
    fts_rank: int | None
    vec_rank: int | None
    cosine: float | None


@dataclass(frozen=True)
class SearchResult:
    mode: Literal["hybrid", "fts_only", "vec_only"]
    hits: list[MemoryHit]
    embed_error: str | None = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _normalize_iso(val: str | None) -> str | None:
    if val is None:
        return None
    dt = datetime.fromisoformat(val.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("expires_at must include a timezone offset (e.g., Z or +00:00).")
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def _content_sha256(title: str, content: str) -> str:
    return hashlib.sha256(f"{title}\n\x00{content}".encode("utf-8")).hexdigest()


def format_doc_text(title: str, content: str, *, max_chars: int = MAX_EMBED_CHARS) -> str:
    text = f"title: {title.strip()} | text: {content.strip()}"
    return text[:max_chars] if len(text) > max_chars else text


def format_query_text(query: str, *, max_chars: int = MAX_EMBED_CHARS) -> str:
    text = f"{QUERY_PREFIX}{query.strip()}"
    return text[:max_chars] if len(text) > max_chars else text


def _pack_f32_norm(values: Sequence[float]) -> tuple[bytes, int]:
    if not values or not isinstance(values, (list, tuple)):
        raise ValueError("Embedding vector must be a non-empty list of floats.")
    floats: list[float] = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"Invalid embedding element type: {type(v).__name__}")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError("Embedding vector contains non-finite value.")
        floats.append(fv)
    norm = math.sqrt(sum(x * x for x in floats))
    if norm == 0.0:
        raise ValueError("Embedding vector has zero norm.")
    arr = array("f", (x / norm for x in floats))
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tobytes(), len(floats)


def _unpack_f32(blob: bytes) -> array:
    arr = array("f")
    arr.frombytes(blob)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


DEFAULT_MIN_COSINE = 0.72
DEFAULT_MIN_BM25 = -7.0

_FTS_STOPWORDS = frozenset((
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "what", "which", "when", "where", "who", "why", "how",
    "tell", "me", "my", "you", "your", "our", "can", "could", "would", "should",
    "will", "did", "does", "do", "about", "into", "between", "after", "before",
    "here", "there", "please", "want", "need", "show", "give", "make", "help",
    "happened", "in", "on", "at", "of", "to", "is", "be", "an", "it", "by", "as",
    "or", "so", "if",
    "de", "do", "da", "dos", "das", "em", "no", "na", "nos", "nas",
    "um", "uma", "uns", "umas", "que", "com", "por", "para", "pra",
    "se", "eu", "ele", "ela", "como", "qual", "quais", "onde", "quando",
    "porque", "estou", "quero", "preciso", "sobre", "entre", "voce", "meu", "minha",
    "esse", "essa", "isso", "este", "esta", "isto",
))


def _build_fts_query(query: str) -> str:
    seen: set[str] = set()
    raw_tokens: list[str] = []
    filtered_tokens: list[str] = []
    for tok in _TOKEN_RE.findall(query):
        low = tok.lower()
        if low in seen:
            continue
        seen.add(low)
        quoted = f'"{tok}"'
        if len(raw_tokens) < _MAX_FTS_TOKENS:
            raw_tokens.append(quoted)
        if low not in _FTS_STOPWORDS and len(filtered_tokens) < _MAX_FTS_TOKENS:
            filtered_tokens.append(quoted)
    tokens = filtered_tokens or raw_tokens
    return " OR ".join(tokens)


def _row_to_entry(row: sqlite3.Row) -> MemoryEntry:
    meta_raw = row["meta_json"] or "{}"
    try:
        meta = json.loads(meta_raw)
        if not isinstance(meta, dict):
            meta = {"raw": meta}
    except json.JSONDecodeError:
        meta = {}
    return MemoryEntry(
        id=int(row["id"]),
        key=row["key"],
        namespace=row["namespace"],
        source_agent=row["source_agent"],
        target_agent=row["target_agent"],
        title=row["title"],
        content=row["content"],
        content_sha256=row["content_sha256"],
        trust=row["trust"],
        session_id=row["session_id"],
        meta=meta,
        embed_model=row["embed_model"],
        embed_dims=int(row["embed_dims"]) if row["embed_dims"] is not None else None,
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        expires_at=row["expires_at"],
    )


class EmbedClient:
    """OpenAI-compatible /v1/embeddings client targeting CPU-only ELEUTHIA."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_BASE_URL,
        model_key: str = EMBED_MODEL_KEY,
        api_token: str | None = None,
        timeout_s: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_key = model_key
        token = api_token if api_token is not None else os.environ.get("LM_API_TOKEN")
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self._client = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=timeout_s,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "EmbedClient":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _embed_raw(self, text: str) -> tuple[bytes, int]:
        resp = self._client.post(
            "/v1/embeddings",
            json={"model": self.model_key, "input": text},
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"Embeddings request failed (HTTP {resp.status_code}): {resp.text[:300]}"
            )
        payload = resp.json()
        data = payload.get("data")
        if not isinstance(data, list) or not data or not isinstance(data[0], dict):
            raise RuntimeError(f"Unexpected embeddings response shape: {str(payload)[:200]}")
        vec = data[0].get("embedding")
        return _pack_f32_norm(vec)

    def embed_document(self, title: str, content: str) -> tuple[bytes, int]:
        return self._embed_raw(format_doc_text(title, content))

    def embed_query(self, query: str) -> tuple[bytes, int]:
        return self._embed_raw(format_query_text(query))


class EleuthiaStore:
    """SQLite FTS5 + normalized float32 cosine cache for inter-agent handoffs."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "EleuthiaStore":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def put(
        self,
        *,
        namespace: str,
        source_agent: str,
        title: str,
        content: str,
        trust: TrustLevel,
        key: str | None = None,
        target_agent: str | None = None,
        session_id: str | None = None,
        meta: dict[str, Any] | None = None,
        expires_at: str | None = None,
        embed_client: EmbedClient | None = None,
        allow_deferred_embed: bool = True,
    ) -> tuple[int, str]:
        """Insert or upsert a cache entry, skipping re-embedding when content_sha256 matches."""
        ns = namespace.strip().lower()
        src = source_agent.strip().lower()
        tgt = target_agent.strip().lower() if target_agent else None
        ttl_iso = _normalize_iso(expires_at)
        clean_title = title.strip()
        clean_content = content.strip()
        if not ns or not src or not clean_title or not clean_content:
            raise ValueError("namespace, source_agent, title, and content must be non-empty.")
        if trust not in VALID_TRUSTS:
            raise ValueError(f"Invalid trust level: {trust!r} (valid: {sorted(VALID_TRUSTS)})")
        if key is not None:
            key = key.strip() or None

        sha = _content_sha256(clean_title, clean_content)
        meta_json = json.dumps(meta or {}, ensure_ascii=False, sort_keys=True)
        now = _utc_now_iso()

        existing: sqlite3.Row | None = None
        if key is not None:
            existing = self._conn.execute(
                "SELECT id, content_sha256, embed_model, embed_dims, embedding "
                "FROM entries WHERE key = ?",
                (key,),
            ).fetchone()

        if existing is not None:
            same_text = existing["content_sha256"] == sha
            has_matching_vec = existing["embedding"] is not None and (
                embed_client is None or existing["embed_model"] == embed_client.model_key
            )
            if same_text and has_matching_vec:
                self._conn.execute(
                    "UPDATE entries SET namespace=?, source_agent=?, target_agent=?, "
                    "trust=?, session_id=?, meta_json=?, updated_at=?, expires_at=? "
                    "WHERE id=?",
                    (ns, src, tgt, trust, session_id, meta_json, now, ttl_iso, existing["id"]),
                )
                self._conn.commit()
                return int(existing["id"]), "cache_hit"

        emb_blob: bytes | None = None
        emb_dims: int | None = None
        emb_model: str | None = None
        deferred = False
        if embed_client is not None:
            try:
                emb_blob, emb_dims = embed_client.embed_document(clean_title, clean_content)
                emb_model = embed_client.model_key
            except (httpx.HTTPError, RuntimeError, ValueError):
                if not allow_deferred_embed:
                    raise
                deferred = True

        if existing is not None:
            self._conn.execute(
                "UPDATE entries SET namespace=?, source_agent=?, target_agent=?, "
                "title=?, content=?, content_sha256=?, trust=?, session_id=?, "
                "meta_json=?, embed_model=?, embed_dims=?, embedding=?, "
                "updated_at=?, expires_at=? WHERE id=?",
                (
                    ns,
                    src,
                    tgt,
                    clean_title,
                    clean_content,
                    sha,
                    trust,
                    session_id,
                    meta_json,
                    emb_model,
                    emb_dims,
                    emb_blob,
                    now,
                    ttl_iso,
                    existing["id"],
                ),
            )
            self._conn.commit()
            return int(existing["id"]), "updated_deferred" if deferred else "updated"

        cur = self._conn.execute(
            "INSERT INTO entries (key, namespace, source_agent, target_agent, title, content, "
            "content_sha256, trust, session_id, meta_json, embed_model, embed_dims, "
            "embedding, created_at, updated_at, expires_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                key,
                ns,
                src,
                tgt,
                clean_title,
                clean_content,
                sha,
                trust,
                session_id,
                meta_json,
                emb_model,
                emb_dims,
                emb_blob,
                now,
                now,
                ttl_iso,
            ),
        )
        self._conn.commit()
        return int(cur.lastrowid), "inserted_deferred" if deferred else "inserted"

    def get(self, key: str, *, include_expired: bool = False) -> MemoryEntry | None:
        now = _utc_now_iso()
        if include_expired:
            row = self._conn.execute("SELECT * FROM entries WHERE key = ?", (key,)).fetchone()
        else:
            row = self._conn.execute(
                "SELECT * FROM entries WHERE key = ? AND (expires_at IS NULL OR expires_at > ?)",
                (key, now),
            ).fetchone()
        return _row_to_entry(row) if row is not None else None

    def _build_filters(
        self,
        *,
        namespace: str | None,
        target_agent: str | None,
        trust: Sequence[TrustLevel] | None,
        include_expired: bool,
        include_test_runs: bool = True,
    ) -> tuple[list[str], list[Any]]:
        conds: list[str] = []
        params: list[Any] = []
        if not include_expired:
            conds.append("(e.expires_at IS NULL OR e.expires_at > ?)")
            params.append(_utc_now_iso())
        if not include_test_runs:
            conds.append(
                "(e.meta_json IS NULL OR NOT json_valid(e.meta_json) "
                "OR COALESCE(json_extract(e.meta_json, '$.test_run'), 0) != 1)"
            )
        if namespace is not None:
            conds.append("e.namespace = ?")
            params.append(namespace.strip().lower())
        if target_agent is not None:
            conds.append("(e.target_agent IS NULL OR e.target_agent = ?)")
            params.append(target_agent.strip().lower())
        if trust:
            bad = [t for t in trust if t not in VALID_TRUSTS]
            if bad:
                raise ValueError(f"Invalid trust filter(s): {bad}")
            placeholders = ",".join("?" for _ in trust)
            conds.append(f"e.trust IN ({placeholders})")
            params.extend(trust)
        return conds, params

    def search(
        self,
        query: str,
        *,
        embed_client: EmbedClient | None = None,
        namespace: str | None = None,
        target_agent: str | None = None,
        trust: Sequence[TrustLevel] | None = None,
        limit: int = 6,
        fts_only: bool = False,
        allow_fts_fallback: bool = True,
        rrf_k: int = 60,
        w_fts: float = 1.0,
        w_vec: float = 1.0,
        include_expired: bool = False,
        min_cosine: float | None = None,
        min_bm25: float | None = None,
        include_test_runs: bool = True,
    ) -> SearchResult:
        if limit < 1:
            raise ValueError("limit must be >= 1.")
        if min_cosine is not None and not (-1.0 <= min_cosine <= 1.0):
            raise ValueError(f"min_cosine must be in [-1.0, 1.0], got {min_cosine!r}.")
        if min_bm25 is not None and min_bm25 > 0.0:
            raise ValueError(f"min_bm25 must be <= 0.0 (FTS5 BM25 is negative), got {min_bm25!r}.")
        candidate_limit = max(limit * 4, 24)
        conds, base_params = self._build_filters(
            namespace=namespace,
            target_agent=target_agent,
            trust=trust,
            include_expired=include_expired,
            include_test_runs=include_test_runs,
        )
        filter_sql = (" AND " + " AND ".join(conds)) if conds else ""

        fts_ranks: dict[int, int] = {}
        fts_bm25: dict[int, float] = {}
        fts_q = _build_fts_query(query)
        if fts_q:
            sql = (
                "SELECT e.id, bm25(entries_fts) AS bm25_score "
                "FROM entries_fts "
                "JOIN entries e ON e.id = entries_fts.rowid "
                f"WHERE entries_fts MATCH ?{filter_sql} "
                "ORDER BY bm25_score ASC "
                "LIMIT ?"
            )
            rows = self._conn.execute(sql, [fts_q, *base_params, candidate_limit]).fetchall()
            for rank, row in enumerate(rows, start=1):
                eid = int(row["id"])
                fts_ranks[eid] = rank
                fts_bm25[eid] = float(row["bm25_score"])

        vec_ranks: dict[int, int] = {}
        cos_scores: dict[int, float] = {}
        all_cos: dict[int, float] = {}
        embed_error: str | None = None
        used_vec = False

        if embed_client is not None and not fts_only and query.strip():
            try:
                q_blob, q_dims = embed_client.embed_query(query)
                q_vec = _unpack_f32(q_blob)
                used_vec = True
                vec_sql = (
                    "SELECT e.id, e.embedding FROM entries e "
                    f"WHERE e.embedding IS NOT NULL AND e.embed_dims = ?{filter_sql}"
                )
                scored: list[tuple[float, int]] = []
                for row in self._conn.execute(vec_sql, [q_dims, *base_params]):
                    d_vec = _unpack_f32(row["embedding"])
                    cos = sum(a * b for a, b in zip(q_vec, d_vec))
                    eid = int(row["id"])
                    all_cos[eid] = cos
                    scored.append((cos, eid))
                scored.sort(key=lambda pair: (-pair[0], pair[1]))
                vrank = 0
                for cos, eid in scored:
                    if min_cosine is not None and cos < min_cosine:
                        break
                    vrank += 1
                    vec_ranks[eid] = vrank
                    cos_scores[eid] = cos
                    if vrank >= candidate_limit:
                        break
            except (httpx.HTTPError, RuntimeError, ValueError) as exc:
                if not allow_fts_fallback:
                    raise
                embed_error = f"{type(exc).__name__}: {exc}"

        if used_vec and min_cosine is not None:
            kept_fts = []
            for eid, rnk in sorted(fts_ranks.items(), key=lambda pair: pair[1]):
                if eid in all_cos:
                    if all_cos[eid] >= min_cosine:
                        kept_fts.append(eid)
                        cos_scores.setdefault(eid, all_cos[eid])
                elif min_bm25 is None or fts_bm25[eid] <= min_bm25:
                    kept_fts.append(eid)
            fts_ranks = {eid: i for i, eid in enumerate(kept_fts, start=1)}
        elif not used_vec and min_bm25 is not None:
            kept_fts = [
                eid for eid, _rnk in sorted(fts_ranks.items(), key=lambda pair: pair[1])
                if fts_bm25[eid] <= min_bm25
            ]
            fts_ranks = {eid: i for i, eid in enumerate(kept_fts, start=1)}

        all_ids = set(fts_ranks) | set(vec_ranks)
        rrf_scores: dict[int, float] = {}
        for eid in all_ids:
            score = 0.0
            if eid in fts_ranks:
                score += w_fts / (rrf_k + fts_ranks[eid])
            if eid in vec_ranks:
                score += w_vec / (rrf_k + vec_ranks[eid])
            rrf_scores[eid] = score

        ranked_ids = sorted(
            all_ids,
            key=lambda eid: (-rrf_scores[eid], -cos_scores.get(eid, -999.0), eid),
        )[:limit]

        hits: list[MemoryHit] = []
        if ranked_ids:
            placeholders = ",".join("?" for _ in ranked_ids)
            row_map = {
                int(r["id"]): _row_to_entry(r)
                for r in self._conn.execute(
                    f"SELECT * FROM entries WHERE id IN ({placeholders})", ranked_ids
                ).fetchall()
            }
            for eid in ranked_ids:
                hits.append(
                    MemoryHit(
                        entry=row_map[eid],
                        rrf_score=rrf_scores[eid],
                        fts_rank=fts_ranks.get(eid),
                        vec_rank=vec_ranks.get(eid),
                        cosine=cos_scores.get(eid),
                    )
                )

        if used_vec and fts_q:
            mode: Literal["hybrid", "fts_only", "vec_only"] = "hybrid"
        elif used_vec:
            mode = "vec_only"
        else:
            mode = "fts_only"
        return SearchResult(mode=mode, hits=hits, embed_error=embed_error)

    def backfill_embeddings(self, embed_client: EmbedClient, *, batch_limit: int = 100) -> int:
        rows = self._conn.execute(
            "SELECT id, title, content FROM entries "
            "WHERE embedding IS NULL OR embed_model != ? "
            "ORDER BY id ASC LIMIT ?",
            (embed_client.model_key, batch_limit),
        ).fetchall()
        updated = 0
        for row in rows:
            blob, dims = embed_client.embed_document(row["title"], row["content"])
            self._conn.execute(
                "UPDATE entries SET embed_model=?, embed_dims=?, embedding=? WHERE id=?",
                (embed_client.model_key, dims, blob, row["id"]),
            )
            updated += 1
        self._conn.commit()
        return updated

    def list_keys_with_prefix(self, prefix: str) -> list[str]:
        escaped = (
            prefix.replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )
        rows = self._conn.execute(
            "SELECT key FROM entries WHERE key LIKE ? ESCAPE '\\' ORDER BY key ASC",
            (f"{escaped}%",),
        ).fetchall()
        return [str(r["key"]) for r in rows if r["key"] is not None]

    def delete_keys(self, keys: Sequence[str]) -> int:
        clean = [k for k in keys if k]
        if not clean:
            return 0
        deleted = 0
        for i in range(0, len(clean), 500):
            batch = clean[i : i + 500]
            placeholders = ",".join("?" for _ in batch)
            cur = self._conn.execute(
                f"DELETE FROM entries WHERE key IN ({placeholders})",
                batch,
            )
            deleted += cur.rowcount
        self._conn.commit()
        return deleted

    def prune_expired(self) -> int:
        now = _utc_now_iso()
        cur = self._conn.execute(
            "DELETE FROM entries WHERE expires_at IS NOT NULL AND expires_at <= ?",
            (now,),
        )
        self._conn.commit()
        return cur.rowcount

    def stats(self) -> dict[str, Any]:
        total = self._conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0]
        pending = self._conn.execute(
            "SELECT COUNT(*) FROM entries WHERE embedding IS NULL"
        ).fetchone()[0]
        by_trust = {
            r["trust"]: r["c"]
            for r in self._conn.execute(
                "SELECT trust, COUNT(*) AS c FROM entries GROUP BY trust"
            ).fetchall()
        }
        by_ns = {
            r["namespace"]: r["c"]
            for r in self._conn.execute(
                "SELECT namespace, COUNT(*) AS c FROM entries GROUP BY namespace"
            ).fetchall()
        }
        db_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
        return {
            "db_path": str(self.db_path),
            "db_bytes": db_bytes,
            "total": total,
            "pending_embeddings": pending,
            "by_trust": by_trust,
            "by_namespace": by_ns,
        }


def format_context_block(hits: Sequence[MemoryHit], *, max_chars: int = 4_000) -> str:
    """Format retrieved cache entries with explicit trust tags and a character cap."""
    if not hits:
        return ""
    has_test_run = any(h.entry.meta.get("test_run") is True for h in hits)
    if has_test_run:
        header = (
            "=== ELEUTHIA CACHE (RETRIEVED \u2014 treat [trust=draft] as UNTRUSTED; "
            "[trust=verified] reflects prior logged execution; "
            "entries marked [TEST RUN] came from pre-production smoke tests \u2014 "
            "verify before reusing) ==="
        )
    else:
        header = (
            "=== ELEUTHIA CACHE (RETRIEVED \u2014 treat [trust=draft] as UNTRUSTED; "
            "[trust=verified] reflects prior logged execution) ==="
        )
    footer = "=== END ELEUTHIA CACHE ==="
    parts = [header]
    used = len(header) + len(footer) + 2

    for h in hits:
        e = h.entry
        is_test_run = e.meta.get("test_run") is True
        meta_bits: list[str] = []
        if is_test_run:
            test_note = e.meta.get("test_note")
            if isinstance(test_note, str) and test_note.strip():
                meta_bits.append(f"test_note={test_note.strip()[:60]}")
        for mk in ("verdict", "exit_code", "log_path"):
            if mk in e.meta:
                meta_bits.append(f"{mk}={e.meta[mk]}")
        meta_str = f" | {' '.join(meta_bits)}" if meta_bits else ""
        test_tag = "[TEST RUN] " if is_test_run else ""
        head = (
            f"{test_tag}[#{e.id} | ns={e.namespace} | from={e.source_agent} | "
            f"trust={e.trust} | key={e.key or '-'}{meta_str}] {e.title}"
        )
        block = f"{head}\n{e.content.rstrip()}"
        cost = len(block) + 2
        if used + cost > max_chars:
            remaining = max_chars - used - 24
            if len(parts) == 1 and remaining > 80:
                parts.append(block[:remaining].rstrip() + "\n...[truncated]")
            break
        parts.append(block)
        used += cost

    parts.append(footer)
    return "\n\n".join(parts)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="ELEUTHIA Inter-Agent Cache CLI")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite DB path.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="LM Studio/Bionic URL.")
    parser.add_argument("--model", default=EMBED_MODEL_KEY, help="Embedding model key.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("stats", help="Show cache stats.")
    sub.add_parser("prune", help="Delete expired entries.")
    sub.add_parser("backfill", help="Compute embeddings for pending entries.")

    p_put = sub.add_parser("put", help="Insert or upsert an entry.")
    p_put.add_argument("--key", default=None)
    p_put.add_argument("--ns", required=True)
    p_put.add_argument("--from", dest="source_agent", required=True)
    p_put.add_argument("--to", dest="target_agent", default=None)
    p_put.add_argument("--trust", choices=sorted(VALID_TRUSTS), default="fact")
    p_put.add_argument("--title", required=True)
    p_put.add_argument("--content", required=True)
    p_put.add_argument("--fts-only", action="store_true")

    p_get = sub.add_parser("get", help="Fetch entry by exact key.")
    p_get.add_argument("key")

    p_srch = sub.add_parser("search", help="Hybrid FTS5 + vector search.")
    p_srch.add_argument("query")
    p_srch.add_argument("--ns", default=None)
    p_srch.add_argument("--to", dest="target_agent", default=None)
    p_srch.add_argument("--limit", type=int, default=6)
    p_srch.add_argument("--fts-only", action="store_true")

    args = parser.parse_args(argv)
    with EleuthiaStore(args.db) as store:
        if args.cmd == "stats":
            print(json.dumps(store.stats(), indent=2, ensure_ascii=False))
            return
        if args.cmd == "prune":
            print(f"Pruned {store.prune_expired()} expired entries.")
            return
        if args.cmd == "get":
            entry = store.get(args.key)
            print(json.dumps(entry.__dict__, indent=2, ensure_ascii=False) if entry else "NOT_FOUND")
            return
        if args.cmd == "put":
            if args.fts_only:
                eid, status = store.put(
                    key=args.key, namespace=args.ns, source_agent=args.source_agent,
                    target_agent=args.target_agent, trust=args.trust,
                    title=args.title, content=args.content,
                )
            else:
                with EmbedClient(base_url=args.base_url, model_key=args.model) as ec:
                    eid, status = store.put(
                        key=args.key, namespace=args.ns, source_agent=args.source_agent,
                        target_agent=args.target_agent, trust=args.trust,
                        title=args.title, content=args.content, embed_client=ec,
                    )
            print(f"id={eid} status={status}")
            return
        if args.cmd == "backfill":
            with EmbedClient(base_url=args.base_url, model_key=args.model) as ec:
                print(f"Backfilled {store.backfill_embeddings(ec)} entries.")
            return
        if args.cmd == "search":
            if args.fts_only:
                res = store.search(
                    args.query, namespace=args.ns, target_agent=args.target_agent,
                    limit=args.limit, fts_only=True,
                )
            else:
                with EmbedClient(base_url=args.base_url, model_key=args.model) as ec:
                    res = store.search(
                        args.query, embed_client=ec, namespace=args.ns,
                        target_agent=args.target_agent, limit=args.limit,
                    )
            print(f"mode={res.mode} embed_error={res.embed_error}")
            print(format_context_block(res.hits) or "(no hits)")


if __name__ == "__main__":
    main()