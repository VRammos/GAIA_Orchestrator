from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import fnmatch
import json
import os
from pathlib import Path
import re
from typing import Literal

import eleuthia

DEFAULT_MAX_FILE_BYTES = 256_000
DEFAULT_CHUNK_CHARS = 1_800
DEFAULT_OVERLAP_LINES = 6

INDEXABLE_EXTS: frozenset[str] = frozenset(
    (
        ".md", ".markdown", ".rst", ".txt",
        ".py", ".kt", ".kts", ".java",
        ".c", ".h", ".cpp", ".hpp",
        ".js", ".mjs", ".ts", ".tsx", ".html", ".css",
        ".sql", ".ps1", ".sh",
        ".json", ".toml", ".yaml", ".yml", ".xml",
    )
)
DOC_EXTS: frozenset[str] = frozenset((".md", ".markdown", ".rst", ".txt"))

DEFAULT_SKIP_DIRS: frozenset[str] = frozenset(
    (
        ".git", "__pycache__", ".venv", "venv", "node_modules",
        ".gradle", "build", "dist", "sandbox_runs", "_bak",
        "memory", "logs", ".idea", ".vscode", ".pytest_cache",
    )
)

SENSITIVE_PATTERNS: tuple[str, ...] = (
    ".env", ".env.*", "*.pem", "*.key", "*.pfx", "*.p12",
    "id_rsa*", "id_ed25519*", "*secret*", "*credential*", "*.kdbx",
)

_BOUNDARY_RE = re.compile(
    r"^\s*(?:#{1,6}\s|(?:async\s+)?def\s+|class\s+|fun\s+|func\s+|export\s+(?:default\s+)?(?:function|class)\s+)"
)


@dataclass(frozen=True)
class TextChunk:
    index: int
    start_line: int
    end_line: int
    text: str


@dataclass
class IndexReport:
    root: str
    tag: str
    files_seen: int = 0
    files_indexed: int = 0
    files_skipped_size: int = 0
    files_skipped_binary: int = 0
    files_skipped_sensitive: int = 0
    files_skipped_empty: int = 0
    chunks_inserted: int = 0
    chunks_updated: int = 0
    chunks_cache_hit: int = 0
    chunks_deferred: int = 0
    chunks_pruned: int = 0
    errors: list[str] = field(default_factory=list)


def _sanitize_tag(name: str) -> str:
    tag = re.sub(r"[^a-z0-9_-]+", "_", name.strip().lower()).strip("_")
    return tag or "local"


def _is_sensitive(filename: str) -> bool:
    low = filename.lower()
    return any(fnmatch.fnmatch(low, pat) for pat in SENSITIVE_PATTERNS)


def _namespace_for_path(path: Path) -> Literal["transcript", "doc", "code"]:
    low_name = path.name.lower()
    if low_name.startswith("transcript_") and path.suffix.lower() == ".md":
        return "transcript"
    if path.suffix.lower() in DOC_EXTS:
        return "doc"
    return "code"


def chunk_text(
    text: str,
    *,
    max_chars: int = DEFAULT_CHUNK_CHARS,
    overlap_lines: int = DEFAULT_OVERLAP_LINES,
) -> list[TextChunk]:
    """Split text into line-aware chunks while keeping hard-wrapped huge lines bounded."""
    if max_chars < 64:
        raise ValueError("max_chars must be >= 64.")
    lines = text.splitlines()
    if not lines or not text.strip():
        return []

    chunks: list[TextChunk] = []
    idx = 0
    n = len(lines)
    max_overlap_chars = max_chars // 4

    while idx < n:
        line = lines[idx]
        if len(line) + 1 > max_chars:
            for offset in range(0, len(line), max_chars):
                piece = line[offset : offset + max_chars]
                if piece.strip():
                    chunks.append(
                        TextChunk(
                            index=len(chunks) + 1,
                            start_line=idx + 1,
                            end_line=idx + 1,
                            text=piece,
                        )
                    )
            idx += 1
            continue

        end = idx
        used = 0
        while end < n:
            cost = len(lines[end]) + 1
            if used + cost > max_chars:
                break
            used += cost
            end += 1

        if end < n:
            min_cut = idx + max(1, (end - idx) // 2)
            for probe in range(end - 1, min_cut - 1, -1):
                if not lines[probe].strip() or _BOUNDARY_RE.match(lines[probe]):
                    end = probe if _BOUNDARY_RE.match(lines[probe]) and probe > min_cut else probe + 1
                    break

        if end <= idx:
            end = idx + 1

        body = "\n".join(lines[idx:end]).strip("\r\n")
        if body.strip():
            chunks.append(
                TextChunk(
                    index=len(chunks) + 1,
                    start_line=idx + 1,
                    end_line=end,
                    text=body,
                )
            )

        if end >= n:
            break

        next_idx = end
        if overlap_lines > 0:
            back = 0
            ov_chars = 0
            while back < overlap_lines and (end - back - 1) > idx:
                cand_len = len(lines[end - back - 1]) + 1
                if ov_chars + cand_len > max_overlap_chars:
                    break
                ov_chars += cand_len
                back += 1
            if back > 0:
                next_idx = end - back

        idx = max(idx + 1, next_idx)

    return chunks


def _iter_files(
    target: Path,
    *,
    skip_dirs: frozenset[str],
    include_logs: bool,
) -> list[Path]:
    if target.is_file():
        return [target]

    effective_skip = skip_dirs - {"logs"} if include_logs else skip_dirs
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(target):
        dirnames[:] = sorted(
            d for d in dirnames
            if d.lower() not in effective_skip
        )
        for fname in sorted(filenames):
            found.append(Path(dirpath) / fname)
    return found


def index_path(
    store: eleuthia.EleuthiaStore,
    target: Path | str,
    *,
    tag: str | None = None,
    embed_client: eleuthia.EmbedClient | None = None,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    overlap_lines: int = DEFAULT_OVERLAP_LINES,
    include_logs: bool = False,
    prune: bool = True,
    dry_run: bool = False,
) -> IndexReport:
    resolved = Path(target).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Path not found: {resolved}")

    is_single_file = resolved.is_file()
    base_dir = resolved.parent if is_single_file else resolved
    tag_clean = _sanitize_tag(tag or base_dir.name)
    report = IndexReport(root=str(resolved), tag=tag_clean)

    emitted_keys: set[str] = set()
    files = _iter_files(resolved, skip_dirs=DEFAULT_SKIP_DIRS, include_logs=include_logs)

    for fpath in files:
        if _is_sensitive(fpath.name):
            report.files_seen += 1
            report.files_skipped_sensitive += 1
            continue

        if fpath.suffix.lower() not in INDEXABLE_EXTS and not is_single_file:
            continue
        report.files_seen += 1

        try:
            size = fpath.stat().st_size
            if size > max_file_bytes:
                report.files_skipped_size += 1
                continue
            raw = fpath.read_bytes()
        except OSError as exc:
            report.errors.append(f"{fpath}: {type(exc).__name__}: {exc}")
            continue

        if b"\x00" in raw:
            report.files_skipped_binary += 1
            continue

        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            report.files_skipped_binary += 1
            continue

        chunks = chunk_text(text, max_chars=chunk_chars, overlap_lines=overlap_lines)
        if not chunks:
            report.files_skipped_empty += 1
            continue

        rel_posix = fpath.relative_to(base_dir).as_posix()
        ns = _namespace_for_path(fpath)
        file_prefix = f"doc:{tag_clean}:{rel_posix}:"
        file_keys: set[str] = set()
        report.files_indexed += 1

        for ch in chunks:
            key = f"{file_prefix}{ch.index:03d}"
            file_keys.add(key)
            emitted_keys.add(key)
            if dry_run:
                continue

            title = f"{rel_posix}#L{ch.start_line}-L{ch.end_line}"
            meta = {
                "path": str(fpath),
                "rel_path": rel_posix,
                "tag": tag_clean,
                "chunk_index": ch.index,
                "start_line": ch.start_line,
                "end_line": ch.end_line,
                "total_chunks": len(chunks),
            }
            _, status = store.put(
                key=key,
                namespace=ns,
                source_agent="indexer",
                target_agent=None,
                trust="artifact",
                title=title,
                content=ch.text,
                meta=meta,
                embed_client=embed_client,
                allow_deferred_embed=True,
            )
            if status == "inserted":
                report.chunks_inserted += 1
            elif status == "updated":
                report.chunks_updated += 1
            elif status == "cache_hit":
                report.chunks_cache_hit += 1
            elif status in ("inserted_deferred", "updated_deferred"):
                report.chunks_deferred += 1

        if prune and not dry_run:
            stale_file_keys = [
                k for k in store.list_keys_with_prefix(file_prefix)
                if k not in file_keys
            ]
            if stale_file_keys:
                report.chunks_pruned += store.delete_keys(stale_file_keys)

    if prune and not dry_run and not is_single_file:
        tag_prefix = f"doc:{tag_clean}:"
        stale_tag_keys = [
            k for k in store.list_keys_with_prefix(tag_prefix)
            if k not in emitted_keys
        ]
        if stale_tag_keys:
            report.chunks_pruned += store.delete_keys(stale_tag_keys)

    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Index local docs/code into ELEUTHIA SQLite cache")
    parser.add_argument("path", help="File or directory to index.")
    parser.add_argument("--tag", default=None, help="Namespace tag prefix (default: folder name).")
    parser.add_argument("--db", default=str(eleuthia.DEFAULT_DB_PATH), help="ELEUTHIA SQLite DB path.")
    parser.add_argument("--base-url", default=eleuthia.DEFAULT_BASE_URL, help="LM Studio/Bionic URL.")
    parser.add_argument("--model", default=eleuthia.EMBED_MODEL_KEY, help="Embedding model key.")
    parser.add_argument("--max-file-bytes", type=int, default=DEFAULT_MAX_FILE_BYTES)
    parser.add_argument("--chunk-chars", type=int, default=DEFAULT_CHUNK_CHARS)
    parser.add_argument("--overlap-lines", type=int, default=DEFAULT_OVERLAP_LINES)
    parser.add_argument("--fts-only", action="store_true", help="Skip embeddings (FTS5-only).")
    parser.add_argument("--include-logs", action="store_true", help="Include logs/ directory.")
    parser.add_argument("--no-prune", action="store_true", help="Keep stale chunks of shrunk/deleted files.")
    parser.add_argument("--dry-run", action="store_true", help="Count files/chunks without writing DB.")
    args = parser.parse_args(argv)

    with eleuthia.EleuthiaStore(args.db) as store:
        if args.fts_only or args.dry_run:
            report = index_path(
                store,
                args.path,
                tag=args.tag,
                embed_client=None,
                max_file_bytes=args.max_file_bytes,
                chunk_chars=args.chunk_chars,
                overlap_lines=args.overlap_lines,
                include_logs=args.include_logs,
                prune=not args.no_prune,
                dry_run=args.dry_run,
            )
        else:
            with eleuthia.EmbedClient(base_url=args.base_url, model_key=args.model) as ec:
                report = index_path(
                    store,
                    args.path,
                    tag=args.tag,
                    embed_client=ec,
                    max_file_bytes=args.max_file_bytes,
                    chunk_chars=args.chunk_chars,
                    overlap_lines=args.overlap_lines,
                    include_logs=args.include_logs,
                    prune=not args.no_prune,
                    dry_run=args.dry_run,
                )
    print(json.dumps(asdict(report), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()