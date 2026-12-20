from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime
import json
from pathlib import Path
import re
import shlex
import subprocess
import sqlite3
import sys
import uuid
import time
from typing import Any, Literal

import httpx

from config import AGENTS, MODELS, load_prompt, validate_prompts
from core.llm_client import LMStudioClient
from memory_pkg import eleuthia
from memory_pkg import artemis
from memory_pkg import eleuthia_index
from core import router
from security import sandbox

SandboxMode = Literal["off", "auto", "docker", "subprocess"]
RagMode = Literal["off", "fts", "hybrid"]

LOGS_DIR = Path(__file__).resolve().parent / "logs"
MAX_ATTACHMENT_BYTES = 48_000
MAX_PROBE_BYTES = 32_000
MAX_PROBE_ECHO_CHARS = 4_000
DEFAULT_TIMEOUT_S = 180.0
SANDBOX_AGENTS: frozenset[str] = frozenset(("hades",))
ARTEMIS_AGENTS: frozenset[str] = frozenset(("hephaestus",))
SANDBOX_MODES: tuple[SandboxMode, ...] = ("off", "auto", "docker", "subprocess")
RAG_MODES: tuple[RagMode, ...] = ("off", "fts", "hybrid")
MAX_RAG_CONTEXT_CHARS = 3_500
MAX_CACHE_CONTENT_CHARS = 3_000
RAG_AUTO_LIMIT = 5
DELEGATION_TARGETS: frozenset[str] = frozenset(("hephaestus", "hades", "minerva"))
MAX_DELEGATION_EXCERPT_CHARS = 400
_CONSULT_TAG_RE = re.compile(
    r"\[CONSULT_SPECIALIST:\s*(HEPHAESTUS|HADES|MINERVA)\s*\|\s*([^\r\n]+)\](?=\s|$|[`*_.,;:])",
    re.IGNORECASE,
)
AGENT_TIMEOUTS_S: dict[str, float] = {
    "elisabet": 300.0,
    "hephaestus": 180.0,
    "minerva": 180.0,
    "hades": 180.0,
    "apollo": 180.0,
    "poseidon": 120.0,
}

HADES_PROBE_SYSTEM_PROMPT = (
    "You are HADES preparing a standalone Python 3 verification script for an "
    "isolated sandbox runner prior to your formal security audit.\n"
    "Rules:\n"
    "1. Do NOT emit 'VERDICT:', audit findings, prose explanations, or tool-call XML blocks.\n"
    "2. Output EITHER exactly one ```python ... ``` code block that executes targeted "
    "checks against the submitted code/claims (boundary cases, regex/stdlib edge cases, "
    "Unicode inputs, invalid/malformed inputs, exception types) and prints concise factual "
    "results using repr() (wrap each test call in try/except Exception as e so one failure does not abort later checks), OR reply strictly with: NO_SANDBOX_TEST\n"
    "3. Copy the exact submitted code verbatim into the script (or import staged .py files "
    "from the current workspace) \u2014 never silently fix bugs or test a rewritten version "
    "unless clearly labeled separately.\n"
    "4. Keep execution fast (<5s), deterministic, offline (no network/socket calls), and "
    "stdlib-only (no third-party installs)."
)

_FILE_REF_RE = re.compile(
    r'(?<!\S)@file\s+(?:"([^"]+)"|\'([^\']+)\'|(\S+))',
    re.IGNORECASE,
)
_BARE_FILE_RE = re.compile(r"(?<!\S)@file(?=$|\s)", re.IGNORECASE)
_FENCED_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)
_EXIT_COMMANDS = frozenset(("exit", "quit", ":q"))


@dataclass(frozen=True)
class Attachment:
    path: Path
    size_bytes: int
    content: str


@dataclass(frozen=True)
class StepResult:
    agent: str
    text: str
    load_time_s: float
    elapsed_s: float
    completion_tokens: int
    tok_per_s: float
    prompt_tokens: int = 0
    reasoning_tokens: int = 0
    content_tokens: int = 0
    reasoning_tokens_estimated: bool = False
    ttft_s: float | None = None
    first_content_s: float | None = None
    finish_reason: str | None = None
    reasoning_chars: int = 0
    sandbox_info: dict[str, Any] | None = None
    cache_info: dict[str, Any] | None = None
    delegation_info: dict[str, Any] | None = None
    artemis_info: dict[str, Any] | None = None


def _fmt_opt_s(val: float | None) -> str:
    return f"{val:.2f}s" if val is not None else "n/a"


def _fmt_tok_breakdown(total: int, reas: int, txt: int, est: bool) -> str:
    reas_str = f"~{reas}" if est else f"{reas}"
    return f"tok={total} (reas={reas_str}, txt={txt})"


def verify_server_models(client: LMStudioClient) -> None:
    """Confirm every configured model_key is present on the LM Studio/Bionic server."""
    server_models = client.list_models()
    server_keys = {
        m.get("key") or m.get("id")
        for m in server_models
        if isinstance(m, dict)
    }
    missing = {
        name: spec.model_key
        for name, spec in MODELS.items()
        if spec.model_key not in server_keys
    }
    if missing:
        raise RuntimeError(f"Missing model keys on server: {missing}")


def extract_attachments(
    raw_input: str,
    *,
    base_dir: Path | None = None,
    max_bytes: int = MAX_ATTACHMENT_BYTES,
) -> tuple[str, list[Attachment]]:
    """Strip @file <path> directives, read UTF-8 text files safely, and return cleaned text."""
    root = base_dir or Path.cwd()
    attachments: list[Attachment] = []
    seen: set[Path] = set()

    def _replace(match: re.Match[str]) -> str:
        raw_path = next(g for g in match.groups() if g is not None)
        candidate = Path(raw_path).expanduser()
        resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
        if not resolved.is_file():
            raise ValueError(f"Attached file not found: {resolved}")

        size = resolved.stat().st_size
        if size > max_bytes:
            raise ValueError(
                f"Attached file exceeds {max_bytes} bytes limit ({size} bytes): {resolved.name}"
            )

        raw_bytes = resolved.read_bytes()
        if b"\x00" in raw_bytes:
            raise ValueError(f"Attached file appears to be binary: {resolved.name}")
        try:
            text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Attached file is not valid UTF-8: {resolved.name}") from exc

        if resolved not in seen:
            seen.add(resolved)
            attachments.append(Attachment(path=resolved, size_bytes=size, content=text))
        return ""

    cleaned = _FILE_REF_RE.sub(_replace, raw_input)
    if _BARE_FILE_RE.search(cleaned):
        raise ValueError('Missing file path after @file (use @file path or @file "path").')

    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if not cleaned:
        raise ValueError("Add a short instruction alongside @file.")
    return cleaned, attachments


def build_routing_text(cleaned_request: str, attachments: list[Attachment]) -> str:
    """Keep leading @agent tags intact while informing GAIA about attached filenames."""
    if not attachments:
        return cleaned_request
    names = ", ".join(a.path.name for a in attachments)
    return f"{cleaned_request}\n[Attached files: {names}]"


def _stage_attachments(
    workspace: Path,
    attachments: list[Attachment],
) -> tuple[list[tuple[str, Attachment]], bool]:
    """Write attachments into the sandbox workspace with case-insensitive name dedup."""
    staged: list[tuple[str, Attachment]] = []
    used_names: set[str] = set()
    has_python = False
    for att in attachments:
        stem = att.path.stem or "file"
        suffix = att.path.suffix
        name = att.path.name
        counter = 2
        while name.lower() in used_names:
            name = f"{stem}_{counter}{suffix}"
            counter += 1
        used_names.add(name.lower())
        sandbox.stage_file(workspace, name, att.content)
        staged.append((name, att))
        if suffix.lower() == ".py":
            has_python = True
    return staged, has_python


def extract_python_probe(text: str) -> str | None:
    """Extract a Python verification script from Pass 1, or None for NO_SANDBOX_TEST."""
    stripped = text.strip()
    if not stripped:
        return None
    first_line = stripped.splitlines()[0].strip().strip("`").rstrip(".").upper()
    if first_line == "NO_SANDBOX_TEST":
        return None

    py_blocks: list[str] = []
    generic_blocks: list[str] = []
    for match in _FENCED_BLOCK_RE.finditer(stripped):
        lang = match.group(1).strip().lower()
        body = match.group(2).strip()
        if not body:
            continue
        if lang in ("python", "py", "python3"):
            py_blocks.append(body)
        elif not lang:
            generic_blocks.append(body)

    if py_blocks:
        return py_blocks[0]
    if generic_blocks:
        return generic_blocks[0]
    return None


def resolve_sandbox_backend(
    mode: SandboxMode,
    *,
    config: sandbox.SandboxConfig | None = None,
) -> sandbox.SubprocessBackend | sandbox.DockerBackend | None:
    """Instantiate the configured sandbox backend, failing clearly if 'docker' is unavailable."""
    if mode == "off":
        return None
    backend = sandbox.create_backend(mode, config=config)
    if mode == "docker" and isinstance(backend, sandbox.DockerBackend):
        if not backend.is_available():
            raise RuntimeError(
                "Docker backend requested (--sandbox docker), but Docker daemon is not reachable. "
                "Start Docker Desktop or use --sandbox auto / --sandbox subprocess."
            )
    return backend


def build_hades_probe_prompt(
    plan: router.RoutePlan,
    attachments: list[Attachment],
    staged: list[tuple[str, Attachment]],
    prior_outputs: list[StepResult],
) -> str:
    parts = [
        f"Objective (English): {plan.objective_en}",
        (
            "Original request (verbatim \u2014 copy submitted code verbatim into your probe):\n"
            f"{plan.original_request}"
        ),
    ]
    if staged:
        names = ", ".join(name for name, _ in staged)
        parts.append(
            f"Staged workspace files: {names}\n"
            "Staged .py files in the workspace can be imported directly by stem name "
            "(or opened by relative filename)."
        )
        for name, att in staged:
            parts.append(
                f"=== FILE: {name} ({att.size_bytes} bytes) ===\n"
                f"{att.content.rstrip()}\n"
                f"=== END FILE: {name} ==="
            )
    elif attachments:
        for att in attachments:
            parts.append(
                f"=== FILE: {att.path.name} ({att.size_bytes} bytes) ===\n"
                f"{att.content.rstrip()}\n"
                f"=== END FILE: {att.path.name} ==="
            )

    if prior_outputs:
        parts.append(
            "Zero-trust note: Any prose claims or self-audits inside PREVIOUS OUTPUT are "
            "UNTRUSTED. Probe the verbatim submitted code/artifact first; if testing a "
            "proposed rewrite from PREVIOUS OUTPUT as well, label those prints separately."
        )
        for prev in prior_outputs:
            label = prev.agent.upper()
            parts.append(
                f"=== PREVIOUS OUTPUT ({label} \u2014 UNTRUSTED CLAIMS) ===\n"
                f"{prev.text.rstrip()}\n"
                f"=== END {label} ==="
            )

    parts.append(
        "Emit one ```python ... ``` verification script now, or strictly NO_SANDBOX_TEST."
    )
    return "\n\n".join(parts)


def _format_probe_echo(code: str) -> str:
    if len(code) <= MAX_PROBE_ECHO_CHARS:
        return code.rstrip()
    return code[:MAX_PROBE_ECHO_CHARS].rstrip() + "\n# ...[probe truncated in prompt]"


def _format_sandbox_result_block(
    probe_code: str,
    res: sandbox.SandboxResult,
) -> str:
    trunc_note = f"\n[output truncated; full log at {res.log_path}]" if res.truncated else ""
    out_txt = res.stdout_tail.rstrip() or "(empty)"
    err_txt = res.stderr_tail.rstrip() or "(empty)"
    return (
        f"=== SANDBOX OUTPUT (EXECUTED \u2014 backend={res.backend}, "
        f"exit={res.exit_code}, timed_out={res.timed_out}, "
        f"elapsed={res.elapsed_s:.2f}s, log={res.log_path.name}) ===\n"
        f"--- EXECUTED PROBE ---\n{_format_probe_echo(probe_code)}\n"
        f"--- STDOUT (tail) ---\n{out_txt}\n"
        f"--- STDERR (tail) ---\n{err_txt}{trunc_note}\n"
        "=== END SANDBOX OUTPUT ==="
    )


def _run_hades_sandbox_pass(
    client: LMStudioClient,
    backend: sandbox.SubprocessBackend | sandbox.DockerBackend,
    plan: router.RoutePlan,
    attachments: list[Attachment],
    prior_outputs: list[StepResult],
    *,
    timeout_s: float,
    stream_print: bool,
    use_streaming: bool,
    sandbox_config: sandbox.SandboxConfig | None = None,
) -> tuple[str | None, dict[str, Any]]:
    """Run Pass 1 probe generation + isolated sandbox execution for HADES."""
    profile = AGENTS["hades"]
    ws = sandbox.create_workspace(sandbox_config, prefix="hades")
    staged, has_python_att = _stage_attachments(ws, attachments)

    if stream_print:
        print(f"  [HADES:PROBE] drafting check script (backend={backend.name})...", flush=True)

    probe_prompt = build_hades_probe_prompt(plan, attachments, staged, prior_outputs)
    thinking_shown = False
    content_started = False
    reas_chunks = 0
    reas_chars = 0
    content_chars = 0
    probe_start = time.perf_counter()
    last_report = probe_start

    def _on_probe_reasoning(chunk: str) -> None:
        nonlocal thinking_shown, reas_chunks, reas_chars, last_report
        now = time.perf_counter()
        reas_chunks += 1
        reas_chars += len(chunk)
        if not thinking_shown:
            print("  [probe thinking...]", flush=True)
            thinking_shown = True
            last_report = now
        elif now - last_report >= 5.0:
            print(
                f"  [probe thinking... {now - probe_start:.1f}s | "
                f"{reas_chunks} chunks | {reas_chars} chars]",
                flush=True,
            )
            last_report = now

    def _on_probe_content(chunk: str) -> None:
        nonlocal content_started, content_chars, last_report
        now = time.perf_counter()
        content_chars += len(chunk)
        if not content_started:
            print(
                f"  [probe writing code... after {now - probe_start:.1f}s, "
                f"{reas_chars} reas chars]",
                flush=True,
            )
            content_started = True
            last_report = now
        elif now - last_report >= 5.0:
            print(
                f"  [probe writing code... {now - probe_start:.1f}s | "
                f"{content_chars} chars]",
                flush=True,
            )
            last_report = now

    try:
        probe_resp = client.chat(
            agent=profile,
            system_prompt=HADES_PROBE_SYSTEM_PROMPT,
            user_prompt=probe_prompt,
            timeout_s=min(timeout_s, 120.0),
            stream=use_streaming,
            on_delta=_on_probe_content if (stream_print and use_streaming) else None,
            on_reasoning_delta=_on_probe_reasoning if (stream_print and use_streaming) else None,
        )
    except BaseException:
        if stream_print:
            elapsed = time.perf_counter() - probe_start
            print(
                f"  [probe aborted at {elapsed:.1f}s | reas={reas_chunks} chunks/"
                f"{reas_chars} chars | content={content_chars} chars]",
                flush=True,
            )
        raise

    base_info: dict[str, Any] = {
        "backend": backend.name,
        "workspace": str(ws),
        "probe_elapsed_s": probe_resp.elapsed_s,
        "probe_tokens": probe_resp.completion_tokens,
        "probe_reasoning_tokens": probe_resp.reasoning_tokens,
        "probe_content_tokens": probe_resp.content_tokens,
        "probe_reasoning_tokens_estimated": probe_resp.reasoning_tokens_estimated,
    }

    probe_code = extract_python_probe(probe_resp.text)
    if probe_code is None:
        base_info["status"] = "skipped"
        if stream_print:
            print("  [SANDBOX] skipped (no runnable probe emitted).", flush=True)
        return None, base_info

    probe_bytes = len(probe_code.encode("utf-8"))
    if probe_bytes > MAX_PROBE_BYTES:
        base_info["status"] = "rejected_size"
        if stream_print:
            print(
                f"  [SANDBOX] NOT EXECUTED (probe {probe_bytes} B > limit {MAX_PROBE_BYTES} B).",
                flush=True,
            )
        ctx = (
            f"=== SANDBOX OUTPUT (NOT EXECUTED \u2014 probe exceeded {MAX_PROBE_BYTES} bytes) ===\n"
            "Mark runtime checks as not executed.\n"
            "=== END SANDBOX OUTPUT ==="
        )
        return ctx, base_info

    try:
        compile(probe_code, "hades_probe.py", "exec")
    except SyntaxError as exc:
        failed_path = sandbox.stage_file(ws, "hades_probe_failed.py", probe_code)
        bad_line = (exc.text or "").rstrip()
        base_info["status"] = "syntax_error"
        base_info["error"] = str(exc)
        base_info["failed_probe_path"] = str(failed_path)
        if stream_print:
            detail = f" | line {exc.lineno}: {bad_line}" if bad_line else ""
            print(
                f"  [SANDBOX] NOT EXECUTED (SyntaxError: {exc}{detail}). "
                f"Saved: {failed_path}",
                flush=True,
            )
        ctx = (
            f"=== SANDBOX OUTPUT (NOT EXECUTED \u2014 SyntaxError: {exc}) ===\n"
            "Probe failed syntax check and was not run; mark runtime checks as not executed.\n"
            "=== END SANDBOX OUTPUT ==="
        )
        return ctx, base_info

    try:
        res = backend.run_python_code(
            ws,
            probe_code,
            filename="hades_probe.py",
            allow_workspace_imports=has_python_att,
        )
    except (RuntimeError, PermissionError, OSError, ValueError) as exc:
        base_info["status"] = "error"
        base_info["error"] = f"{type(exc).__name__}: {exc}"
        if stream_print:
            print(f"  [SANDBOX] ERROR ({type(exc).__name__}: {exc}).", flush=True)
        ctx = (
            f"=== SANDBOX OUTPUT (NOT EXECUTED \u2014 {type(exc).__name__}: {exc}) ===\n"
            "Sandbox failed to execute; mark runtime checks as not executed.\n"
            "=== END SANDBOX OUTPUT ==="
        )
        return ctx, base_info

    base_info.update(
        {
            "status": "timed_out" if res.timed_out else "executed",
            "exit_code": res.exit_code,
            "timed_out": res.timed_out,
            "truncated": res.truncated,
            "elapsed_s": res.elapsed_s,
            "log_path": str(res.log_path),
            "stdout_tail": res.stdout_tail,
            "stderr_tail": res.stderr_tail,
        }
    )

    if stream_print:
        print(
            f"  [SANDBOX] {res.backend} | exit={res.exit_code} | "
            f"timed_out={res.timed_out} | {res.elapsed_s:.2f}s | log={res.log_path.name}",
            flush=True,
        )
        if res.stdout_tail.strip():
            preview = res.stdout_tail.strip()
            if len(preview) > 600:
                preview = preview[:600] + "\n...[truncated in console]"
            print(f"  [SANDBOX stdout]\n{preview}", flush=True)
        if res.stderr_tail.strip():
            epreview = res.stderr_tail.strip()
            if len(epreview) > 400:
                epreview = epreview[:400] + "\n...[truncated in console]"
            print(f"  [SANDBOX stderr]\n{epreview}", flush=True)

    return _format_sandbox_result_block(probe_code, res), base_info



def _extract_verdict(text: str) -> str | None:
    for line in text.splitlines():
        clean = line.strip()
        if not clean:
            continue
        m = re.match(r"^VERDICT:\s*(APPROVED|REJECTED)\b", clean, re.IGNORECASE)
        return m.group(1).upper() if m else None
    return None


def _clip_for_cache(text: str, max_chars: int = MAX_CACHE_CONTENT_CHARS) -> str:
    clean = text.strip()
    if len(clean) <= max_chars:
        return clean
    cut = clean.rfind("\n", 0, max_chars)
    if cut < max_chars // 2:
        cut = max_chars
    return clean[:cut].rstrip() + "\n...[truncated; see logs/transcript_*.md]"


def _build_cache_record(
    plan: router.RoutePlan,
    step: StepResult,
    session_id: str,
    step_index: int,
) -> dict[str, Any]:
    agent = step.agent.lower()
    si = step.sandbox_info or {}
    sandbox_ran = si.get("status") in ("executed", "timed_out")
    verdict = _extract_verdict(step.text) if agent == "hades" else None

    if agent == "hades" and sandbox_ran:
        namespace = "finding"
        trust: eleuthia.TrustLevel = "verified"
    elif agent == "hades":
        namespace = "finding"
        trust = "draft"
    elif agent == "hephaestus":
        ai = step.artemis_info or {}
        namespace = "handoff"
        if (
            ai.get("status") == "passed"
            and sandbox_ran
            and si.get("exit_code") == 0
            and not si.get("timed_out")
        ):
            trust = "verified"
        else:
            trust = "draft"
    elif agent in ("elisabet", "minerva"):
        namespace = "handoff"
        trust = "draft"
    else:
        namespace = "note"
        trust = "draft"

    title_base = " ".join(plan.objective_en.split())[:90] or f"{agent} output"
    title = f"[{verdict}] {title_base}" if verdict else title_base
    body = _clip_for_cache(step.text)
    meta: dict[str, Any] = {
        "route": plan.agent_sequence,
        "mode": plan.mode,
    }
    if step.delegation_info:
        meta["consulted_specialist"] = step.delegation_info.get("specialist")
        meta["consulted_trust"] = step.delegation_info.get("specialist_cache_trust")
    if agent == "hephaestus" and step.artemis_info:
        ai = step.artemis_info
        meta["artemis"] = {
            k: ai.get(k)
            for k in (
                "status", "attempts", "max_attempts", "retries_used",
                "stop_reason", "initial_checks", "final_checks",
                "static_warnings", "check_count_decreased",
            )
            if k in ai
        }
        if si:
            for k in ("backend", "status", "exit_code", "timed_out", "log_path"):
                if k in si:
                    meta[k] = si[k]
        if trust == "verified":
            body += (
                f"\n\n[artemis: PASSED on attempt {ai.get('attempts')}/{ai.get('max_attempts')} | "
                f"backend={si.get('backend')}, exit={si.get('exit_code')}, "
                f"checks={ai.get('final_checks')}, log={si.get('log_path')}]"
            )
        elif ai.get("status") not in ("sandbox_off", "disabled"):
            body += (
                f"\n\n[artemis: NOT VERIFIED (status={ai.get('status')}, "
                f"attempts={ai.get('attempts')}/{ai.get('max_attempts')}, "
                f"stop={ai.get('stop_reason', 'n/a')})]"
            )
    if agent == "hades":
        if verdict:
            meta["verdict"] = verdict
        if si:
            for k in ("backend", "status", "exit_code", "timed_out", "log_path"):
                if k in si:
                    meta[k] = si[k]
            if sandbox_ran:
                body += (
                    f"\n\n[sandbox: backend={si.get('backend')}, "
                    f"exit={si.get('exit_code')}, timed_out={si.get('timed_out')}, "
                    f"log={si.get('log_path')} | NOTE: findings reflect sandbox execution; "
                    "any Proposed Fix code was NOT executed or verified]"
                )

    return {
        "key": f"{agent}:{session_id}:{step_index + 1}",
        "namespace": namespace,
        "source_agent": agent,
        "target_agent": None,
        "title": title,
        "content": body,
        "trust": trust,
        "session_id": session_id,
        "meta": meta,
    }


def _print_recall_results(res: eleuthia.SearchResult) -> None:
    note = f" (embed fallback: {res.embed_error})" if res.embed_error else ""
    print(f"[ELEUTHIA] mode={res.mode} | hits={len(res.hits)}{note}")
    for h in res.hits:
        e = h.entry
        cos_s = f"{h.cosine:.3f}" if h.cosine is not None else "n/a"
        print(
            f"  #{e.id} [{e.trust}|{e.namespace}|from={e.source_agent}] "
            f"key={e.key or '-'} | fts={h.fts_rank} vec={h.vec_rank} cos={cos_s}"
        )
        print(f"     {e.title}")
        snippet = " ".join(e.content.split())[:160]
        print(f"     {snippet}")


def _handle_remember_cmd(
    store: eleuthia.EleuthiaStore,
    body: str,
    *,
    rag_mode: RagMode,
) -> None:
    parts = [part.strip() for part in body.split("|", 2)]
    if len(parts) == 2 and all(parts):
        key, title, content = None, parts[0], parts[1]
    elif len(parts) == 3 and all(parts):
        key, title, content = parts[0], parts[1], parts[2]
    else:
        print("Usage: :remember <title> | <content>   OR   :remember <key> | <title> | <content>")
        return
    if rag_mode == "hybrid":
        with eleuthia.EmbedClient() as ec:
            eid, status = store.put(
                key=key,
                namespace="note",
                source_agent="user",
                trust="fact",
                title=title,
                content=content,
                embed_client=ec,
                allow_deferred_embed=True,
            )
    else:
        eid, status = store.put(
            key=key,
            namespace="note",
            source_agent="user",
            trust="fact",
            title=title,
            content=content,
        )
    print(f"[ELEUTHIA] saved id={eid} status={status} (trust=fact, key={key or '-'})")


def extract_consult_request(text: str) -> tuple[str, str] | None:
    """Extract [CONSULT_SPECIALIST: AGENT | question] outside fenced code blocks."""
    if not text or "CONSULT_SPECIALIST:" not in text.upper():
        return None
    cleaned = _FENCED_BLOCK_RE.sub("", text)
    for line in cleaned.splitlines():
        if "CONSULT_SPECIALIST:" not in line.upper():
            continue
        for seg in re.split(r"(?=\[CONSULT_SPECIALIST:)", line, flags=re.IGNORECASE):
            m = _CONSULT_TAG_RE.search(seg)
            if m:
                target = m.group(1).strip().lower()
                question = m.group(2).strip()
                if target in DELEGATION_TARGETS and len(question) >= 3:
                    return target, question
    return None


def build_apollo_synthesis_prompt(
    plan: router.RoutePlan,
    attachments: list[Attachment],
    *,
    specialist: str,
    question: str,
    specialist_step: StepResult,
    rag_context: str | None = None,
) -> str:
    spec_label = specialist.upper()
    si = specialist_step.sandbox_info or {}
    sandbox_ran = si.get("status") in ("executed", "timed_out")
    if sandbox_ran:
        trust_note = (
            f"Specialist verification note: {spec_label} ran Python checks in sandbox "
            f"(backend={si.get('backend')}, exit={si.get('exit_code')}, "
            f"timed_out={si.get('timed_out')}, log={si.get('log_path')}). "
            "Findings reflect executed output; any Proposed Fix code inside the reply "
            "was NOT executed unless confirmed."
        )
    else:
        trust_note = (
            f"Specialist verification note: {spec_label} replied in text-only mode "
            "(no sandbox execution). Treat unexecuted claims accurately and avoid "
            "claiming runtime tests passed."
        )

    parts = [
        (
            "Runtime: delegation synthesis pass (final reply). Do NOT emit another "
            "[CONSULT_SPECIALIST: ...] tag or any tool-call XML blocks."
        ),
        f"Objective (English): {plan.objective_en}",
        f"Original request (verbatim \u2014 match the user's language naturally):\n{plan.original_request}",
        f"Delegated question sent to {spec_label}: {question}",
        trust_note,
    ]
    for att in attachments:
        parts.append(
            f"=== FILE: {att.path.name} ({att.size_bytes} bytes) ===\n"
            f"{att.content.rstrip()}\n"
            f"=== END FILE: {att.path.name} ==="
        )
    if rag_context is not None:
        parts.append(
            "Cross-turn memory note: Treat ELEUTHIA CACHE as prior context; "
            "any Proposed Fix inside a cached audit was NOT executed unless a later "
            "sandbox run confirms it."
        )
        parts.append(rag_context)
    parts.append(
        f"=== SPECIALIST CONSULTATION ({spec_label}) ===\n"
        f"{specialist_step.text.rstrip()}\n"
        f"=== END {spec_label} ==="
    )
    parts.append(
        f"Explain {spec_label}'s answer clearly for the user in their language "
        "(distinguishing sandbox-executed facts from unexecuted claims or Proposed Fix snippets), "
        "keeping exact identifiers/paths/code verbatim. If tutoring a new "
        "topic, end with one short practical question or mini-challenge."
    )
    return "\n\n".join(parts)


def _run_apollo_delegation(
    *,
    client: LMStudioClient,
    plan: router.RoutePlan,
    apollo_step: StepResult,
    specialist: str,
    question: str,
    attachments: list[Attachment],
    prior_outputs: list[StepResult],
    rag_context: str | None,
    rag_mode: RagMode,
    active_store: eleuthia.EleuthiaStore | None,
    active_ec: eleuthia.EmbedClient | None,
    session_id: str,
    step_index: int,
    backend: sandbox.SubprocessBackend | sandbox.DockerBackend | None,
    sandbox_config: sandbox.SandboxConfig | None,
    timeout_s: float,
    stream_print: bool,
    use_streaming: bool,
) -> tuple[StepResult, bool, str]:
    """Handle one-hop APOLLO -> specialist consultation -> APOLLO synthesis."""
    spec_label = specialist.upper()
    spec_profile = AGENTS[specialist]
    spec_system = load_prompt(spec_profile)
    spec_timeout = AGENT_TIMEOUTS_S.get(specialist, DEFAULT_TIMEOUT_S)

    if stream_print:
        print(
            f"  [APOLLO:DELEGATE] -> {spec_label} | question: {question}",
            flush=True,
        )

    consult_plan = router.RoutePlan(
        agent_sequence=[specialist],
        objective_en=question,
        original_request=(
            f"@{specialist} {question}\n\n"
            f"[Delegated by APOLLO; original user request: {plan.original_request}]"
        ),
        confidence="high",
        reason=f"Delegated by APOLLO: {question[:80]}",
        mode="explicit",
    )

    spec_sandbox_ctx: str | None = None
    spec_sandbox_info: dict[str, Any] | None = None
    if backend is not None and specialist in SANDBOX_AGENTS:
        spec_sandbox_ctx, spec_sandbox_info = _run_hades_sandbox_pass(
            client,
            backend,
            consult_plan,
            attachments,
            prior_outputs,
            timeout_s=spec_timeout,
            stream_print=stream_print,
            use_streaming=use_streaming,
            sandbox_config=sandbox_config,
        )

    spec_rag_ctx: str | None = None
    if active_store is not None and rag_mode != "off":
        try:
            s_search = active_store.search(
                question,
                embed_client=active_ec,
                target_agent=specialist,
                limit=RAG_AUTO_LIMIT,
                fts_only=(rag_mode == "fts"),
                allow_fts_fallback=True,
                min_cosine=eleuthia.DEFAULT_MIN_COSINE,
                min_bm25=eleuthia.DEFAULT_MIN_BM25,
                include_test_runs=False,
            )
            s_hits = [h for h in s_search.hits if h.entry.session_id != session_id][:RAG_AUTO_LIMIT]
            spec_rag_ctx = eleuthia.format_context_block(s_hits, max_chars=MAX_RAG_CONTEXT_CHARS) or None
        except (sqlite3.Error, OSError, ValueError, RuntimeError, httpx.HTTPError):
            spec_rag_ctx = None

    spec_prompt = build_specialist_prompt(
        consult_plan,
        attachments,
        prior_outputs,
        0,
        sandbox_context=spec_sandbox_ctx,
        rag_context=spec_rag_ctx,
    )

    spec_thinking = False

    def _on_spec_reas(_chunk: str) -> None:
        nonlocal spec_thinking
        if not spec_thinking:
            print(f"  [{spec_label} thinking...]", flush=True)
            spec_thinking = True

    spec_resp = client.chat(
        agent=spec_profile,
        system_prompt=spec_system,
        user_prompt=spec_prompt,
        timeout_s=spec_timeout,
        stream=use_streaming,
        on_reasoning_delta=_on_spec_reas if (stream_print and use_streaming) else None,
    )
    spec_step = StepResult(
        agent=specialist,
        text=spec_resp.text,
        load_time_s=float(spec_resp.load_time_s or 0.0),
        elapsed_s=spec_resp.elapsed_s,
        completion_tokens=spec_resp.completion_tokens,
        tok_per_s=spec_resp.tok_per_s,
        prompt_tokens=spec_resp.prompt_tokens,
        reasoning_tokens=spec_resp.reasoning_tokens,
        content_tokens=spec_resp.content_tokens,
        reasoning_tokens_estimated=spec_resp.reasoning_tokens_estimated,
        ttft_s=spec_resp.ttft_s,
        first_content_s=spec_resp.first_content_s,
        finish_reason=spec_resp.finish_reason,
        reasoning_chars=len(spec_resp.reasoning_text),
        sandbox_info=spec_sandbox_info,
    )

    spec_cache_key: str | None = None
    spec_cache_trust: str | None = None
    if active_store is not None and rag_mode != "off" and spec_step.text.strip():
        try:
            rec = _build_cache_record(consult_plan, spec_step, session_id, step_index)
            rec["key"] = f"{specialist}:{session_id}:consult_{step_index + 1}"
            rec["meta"]["delegated_by"] = "apollo"
            eid, st = active_store.put(
                **rec,
                embed_client=active_ec if rag_mode == "hybrid" else None,
                allow_deferred_embed=True,
            )
            spec_cache_key = rec["key"]
            spec_cache_trust = rec["trust"]
            if stream_print:
                print(
                    f"  [ELEUTHIA] cached specialist id={eid} ({st}, trust={spec_cache_trust}, key={spec_cache_key})",
                    flush=True,
                )
        except (sqlite3.Error, OSError, ValueError, RuntimeError, httpx.HTTPError) as exc:
            if stream_print:
                print(f"  [ELEUTHIA WARN] specialist cache write skipped ({type(exc).__name__}: {exc})", flush=True)

    if stream_print:
        stok = _fmt_tok_breakdown(
            spec_step.completion_tokens,
            spec_step.reasoning_tokens,
            spec_step.content_tokens,
            spec_step.reasoning_tokens_estimated,
        )
        print(
            f"  [APOLLO:DELEGATE] {spec_label} done | load={spec_step.load_time_s:.2f}s | "
            f"gen={spec_step.elapsed_s:.2f}s | {stok} | {spec_step.tok_per_s:.1f} tok/s",
            flush=True,
        )
        print("  [APOLLO:SYNTH] synthesizing verified answer...", flush=True)

    apollo_profile = AGENTS["apollo"]
    apollo_system = load_prompt(apollo_profile)
    synth_prompt = build_apollo_synthesis_prompt(
        plan,
        attachments,
        specialist=specialist,
        question=question,
        specialist_step=spec_step,
        rag_context=rag_context,
    )

    synth_thinking = False
    synth_printed = False
    synth_last_char = ""

    def _on_synth_reas(_chunk: str) -> None:
        nonlocal synth_thinking
        if not synth_thinking:
            print("  [thinking...]", flush=True)
            synth_thinking = True

    def _on_synth_delta(chunk: str) -> None:
        nonlocal synth_printed, synth_last_char
        if not synth_printed:
            print()
            synth_printed = True
        print(chunk, end="", flush=True)
        synth_last_char = chunk[-1]

    try:
        synth_resp = client.chat(
            agent=apollo_profile,
            system_prompt=apollo_system,
            user_prompt=synth_prompt,
            timeout_s=timeout_s,
            stream=use_streaming,
            on_delta=_on_synth_delta if (stream_print and use_streaming) else None,
            on_reasoning_delta=_on_synth_reas if (stream_print and use_streaming) else None,
        )
    except BaseException:
        if stream_print and synth_printed and synth_last_char != "\n":
            print()
        raise

    if stream_print and synth_printed and synth_last_char != "\n":
        print()
        synth_last_char = "\n"

    suppressed = extract_consult_request(synth_resp.text) is not None
    delegation_info: dict[str, Any] = {
        "specialist": specialist,
        "question": question,
        "pass1_tokens": apollo_step.completion_tokens,
        "pass1_reasoning_tokens": apollo_step.reasoning_tokens,
        "pass1_elapsed_s": apollo_step.elapsed_s,
        "specialist_load_time_s": spec_step.load_time_s,
        "specialist_elapsed_s": spec_step.elapsed_s,
        "specialist_tokens": spec_step.completion_tokens,
        "specialist_reasoning_tokens": spec_step.reasoning_tokens,
        "specialist_sandbox": spec_sandbox_info,
        "specialist_cache_key": spec_cache_key,
        "specialist_cache_trust": spec_cache_trust,
        "specialist_excerpt": spec_step.text.strip()[:MAX_DELEGATION_EXCERPT_CHARS],
        "pass2_suppressed_tag": suppressed,
    }
    apollo_final = StepResult(
        agent="apollo",
        text=synth_resp.text,
        load_time_s=float(synth_resp.load_time_s or 0.0),
        elapsed_s=synth_resp.elapsed_s,
        completion_tokens=synth_resp.completion_tokens,
        tok_per_s=synth_resp.tok_per_s,
        prompt_tokens=synth_resp.prompt_tokens,
        reasoning_tokens=synth_resp.reasoning_tokens,
        content_tokens=synth_resp.content_tokens,
        reasoning_tokens_estimated=synth_resp.reasoning_tokens_estimated,
        ttft_s=synth_resp.ttft_s,
        first_content_s=synth_resp.first_content_s,
        finish_reason=synth_resp.finish_reason,
        reasoning_chars=len(synth_resp.reasoning_text),
        sandbox_info=spec_sandbox_info,
        cache_info=apollo_step.cache_info,
        delegation_info=delegation_info,
    )
    return apollo_final, synth_printed, synth_last_char


def _parse_index_args(arg_str: str) -> dict[str, Any]:
    tokens = [t.strip().strip('"').strip("'") for t in shlex.split(arg_str, posix=False)]
    path_tok: str | None = None
    tag: str | None = None
    fts_only = False
    include_logs = False
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        low = tok.lower()
        if low == "--fts-only":
            fts_only = True
        elif low == "--include-logs":
            include_logs = True
        elif low == "--tag":
            if i + 1 >= len(tokens):
                raise ValueError("Missing value after --tag.")
            i += 1
            tag = tokens[i]
        elif tok.startswith("-"):
            raise ValueError(f"Unknown :index flag: {tok!r}")
        elif path_tok is None:
            path_tok = tok
        else:
            raise ValueError(f"Unexpected extra argument to :index: {tok!r}")
        i += 1
    if not path_tok:
        raise ValueError("Usage: :index <path> [--tag NAME] [--fts-only] [--include-logs]")
    return {"path": path_tok, "tag": tag, "fts_only": fts_only, "include_logs": include_logs}


def _run_hephaestus_artemis_pass(
    *,
    client: LMStudioClient,
    backend: sandbox.SubprocessBackend | sandbox.DockerBackend,
    plan: router.RoutePlan,
    initial_step: StepResult,
    attachments: list[Attachment],
    sandbox_config: sandbox.SandboxConfig | None,
    timeout_s: float,
    artemis_retries: int,
    stream_print: bool,
    use_streaming: bool,
) -> tuple[StepResult, bool, str]:
    profile = AGENTS["hephaestus"]
    system_prompt = load_prompt(profile)
    ws = sandbox.create_workspace(sandbox_config, prefix="artemis")
    staged, has_python_att = _stage_attachments(ws, attachments)
    staged_stems = {Path(name).stem for name, _ in staged}
    att_blocks = [
        f"=== FILE: {att.path.name} ({att.size_bytes} bytes) ===\n"
        f"{att.content.rstrip()}\n"
        f"=== END FILE: {att.path.name} ==="
        for att in attachments
    ]

    printed_retry = False
    last_char = "\n"

    def _invoke_retry(retry_prompt: str, _attempt_num: int, _max_attempts: int) -> artemis.RetryResponse:
        nonlocal printed_retry, last_char
        thinking_shown = False
        retry_printed = False
        retry_last = ""

        def _on_reas(_chunk: str) -> None:
            nonlocal thinking_shown
            if not thinking_shown:
                print("  [thinking...]", flush=True)
                thinking_shown = True

        def _on_delta(chunk: str) -> None:
            nonlocal retry_printed, retry_last, printed_retry, last_char
            if not retry_printed:
                print()
                retry_printed = True
                printed_retry = True
            print(chunk, end="", flush=True)
            retry_last = chunk[-1]
            last_char = retry_last

        try:
            r = client.chat(
                agent=profile,
                system_prompt=system_prompt,
                user_prompt=retry_prompt,
                timeout_s=timeout_s,
                stream=use_streaming,
                on_delta=_on_delta if (stream_print and use_streaming) else None,
                on_reasoning_delta=_on_reas if (stream_print and use_streaming) else None,
            )
        except BaseException:
            if stream_print and retry_printed and retry_last != "\n":
                print()
            raise

        if stream_print and retry_printed and retry_last != "\n":
            print()
            last_char = "\n"
        elif stream_print and not retry_printed and r.text:
            print()
            print(r.text.rstrip())
            printed_retry = True
            last_char = "\n"

        r_step = StepResult(
            agent="hephaestus",
            text=r.text,
            load_time_s=float(r.load_time_s or 0.0),
            elapsed_s=r.elapsed_s,
            completion_tokens=r.completion_tokens,
            tok_per_s=r.tok_per_s,
            prompt_tokens=r.prompt_tokens,
            reasoning_tokens=r.reasoning_tokens,
            content_tokens=r.content_tokens,
            reasoning_tokens_estimated=r.reasoning_tokens_estimated,
            ttft_s=r.ttft_s,
            first_content_s=r.first_content_s,
            finish_reason=r.finish_reason,
            reasoning_chars=len(r.reasoning_text),
            cache_info=initial_step.cache_info,
        )
        return artemis.RetryResponse(
            text=r.text,
            elapsed_s=r.elapsed_s,
            completion_tokens=r.completion_tokens,
            step_obj=r_step,
        )

    outcome = artemis.run_artemis_loop(
        backend=backend,
        workspace=ws,
        initial_text=initial_step.text,
        initial_step_obj=initial_step,
        objective_en=plan.objective_en,
        original_request=plan.original_request,
        attachment_blocks=att_blocks,
        has_python_attachments=has_python_att,
        staged_stems=staged_stems,
        invoke_retry=_invoke_retry,
        max_retries=artemis_retries,
        stream_print=stream_print,
    )
    final_step = replace(
        outcome.final_step_obj,
        sandbox_info=outcome.sandbox_info,
        artemis_info=outcome.artemis_info,
        cache_info=initial_step.cache_info,
    )
    return final_step, printed_retry, last_char


def build_specialist_prompt(
    plan: router.RoutePlan,
    attachments: list[Attachment],
    prior_outputs: list[StepResult],
    step_index: int,
    *,
    sandbox_context: str | None = None,
    rag_context: str | None = None,
) -> str:
    if sandbox_context is not None:
        runtime_notice = (
            "Runtime: two-pass sandbox active (Python checks were attempted in an isolated "
            "runner; do NOT emit tool-call XML blocks). Treat SANDBOX OUTPUT below as executed "
            "ground truth for the exact cases tested; mark any untested check as not executed."
        )
    else:
        runtime_notice = (
            "Runtime: text-only (no shell, terminal, or file tools). Do NOT emit "
            "tool-call XML blocks; mark unrun checks as not executed."
        )

    current_agent = plan.agent_sequence[step_index].lower()
    if current_agent == "hades":
        prompt_check = (
            "Prompt check: If the objective or context has a real flaw, contradiction, "
            "or missing evidence, add a 1-2 line 'PROMPT NOTE:' right after Line 1 VERDICT. "
            "Otherwise omit it."
        )
    else:
        prompt_check = (
            "Prompt check: If the objective or context has a real flaw, contradiction, "
            "or missing evidence, add a 1-2 line 'PROMPT NOTE:' at the top of your response. "
            "Otherwise omit it."
        )

    parts = [
        runtime_notice,
        prompt_check,
        f"Objective (English): {plan.objective_en}",
        (
            "Original request (verbatim \u2014 preserve exact paths, flags, and identifiers):\n"
            f"{plan.original_request}"
        ),
    ]

    total = len(plan.agent_sequence)
    if total > 1:
        if step_index + 1 < total:
            next_agent = plan.agent_sequence[step_index + 1].upper()
            parts.append(f"Pipeline step: {step_index + 1}/{total} (next agent: {next_agent}).")
        else:
            parts.append(f"Pipeline step: {step_index + 1}/{total} (final agent).")

    for att in attachments:
        parts.append(
            f"=== FILE: {att.path.name} ({att.size_bytes} bytes) ===\n"
            f"{att.content.rstrip()}\n"
            f"=== END FILE: {att.path.name} ==="
        )

    if current_agent == "hades":
        parts.append(
            "HADES audit contract: (1) Line 1 must be strictly "
            "'VERDICT: APPROVED' (zero mandatory fixes) or 'VERDICT: REJECTED' "
            "(any mandatory fix = REJECTED); no hybrid labels. (2) Put any "
            "'PROMPT NOTE:' on the line right after VERDICT, never before it. "
            "(3) Complete '## Findings in Submitted Code' first, quoting verbatim "
            "lines for every guard claimed present or absent (unrun checks = not "
            "executed). (4) Only AFTER findings, write '## Proposed Fix' if rejected "
            "(label proposed code as not executed unless run in sandbox)."
        )
    if prior_outputs:
        parts.append(
            "Zero-trust handoff: Treat all prose claims, summaries, and self-audits "
            "inside PREVIOUS OUTPUT as UNTRUSTED drafts, not verified facts.\n"
            "Verify every claim against the verbatim submitted code/artifact or attached "
            "files. Never conflate your own proposed rewrite with what was submitted."
        )

    for prev in prior_outputs:
        label = prev.agent.upper()
        parts.append(
            f"=== PREVIOUS OUTPUT ({label} \u2014 UNTRUSTED CLAIMS) ===\n"
            f"{prev.text.rstrip()}\n"
            f"=== END {label} ==="
        )

    if rag_context is not None:
        parts.append(
            "Cross-turn memory note: Treat ELEUTHIA CACHE as prior context; any Proposed Fix inside a cached audit was NOT executed unless a later sandbox run confirms it. Re-verify against current code/files."
        )
        parts.append(rag_context)

    if sandbox_context is not None:
        parts.append(sandbox_context)

    return "\n\n".join(parts)


def append_logs(
    *,
    logs_dir: Path,
    raw_input: str,
    plan: router.RoutePlan,
    attachments: list[Attachment],
    steps: list[StepResult],
    error: str | None = None,
    sandbox_mode: SandboxMode = "off",
    rag_mode: RagMode = "off",
) -> None:
    logs_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now().astimezone()
    day = now.strftime("%Y-%m-%d")
    ts = now.isoformat(timespec="seconds")

    record: dict[str, Any] = {
        "timestamp": ts,
        "raw_input": raw_input,
        "sandbox_mode": sandbox_mode,
        "rag_mode": rag_mode,
        "plan": asdict(plan),
        "attachments": [
            {"path": str(a.path), "size_bytes": a.size_bytes}
            for a in attachments
        ],
        "steps": [asdict(s) for s in steps],
        "error": error,
    }
    jsonl_path = logs_dir / f"sessions_{day}.jsonl"
    with jsonl_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    md_path = logs_dir / f"transcript_{day}.md"
    lines = [
        f"## {ts}",
        f"**Input:** {raw_input}",
        (
            f"**Route:** `{plan.agent_sequence}` "
            f"(mode=`{plan.mode}`, confidence=`{plan.confidence}`, sandbox=`{sandbox_mode}`, rag=`{rag_mode}`) "
            f"\u2014 {plan.reason}"
        ),
    ]
    if attachments:
        files_str = ", ".join(f"`{a.path.name}` ({a.size_bytes} B)" for a in attachments)
        lines.append(f"**Attachments:** {files_str}")
    if plan.mode == "gaia":
        gaia_tok = _fmt_tok_breakdown(
            plan.completion_tokens,
            plan.reasoning_tokens,
            plan.content_tokens,
            plan.reasoning_tokens_estimated,
        )
        lines.append(
            f"**GAIA:** load={plan.load_time_s:.2f}s | ttft={_fmt_opt_s(plan.ttft_s)} | "
            f"first_txt={_fmt_opt_s(plan.first_content_s)} | gen={plan.elapsed_s:.2f}s | "
            f"{gaia_tok} | {plan.tok_per_s:.1f} tok/s | finish={plan.finish_reason or 'n/a'}"
        )
    for step in steps:
        step_tok = _fmt_tok_breakdown(
            step.completion_tokens,
            step.reasoning_tokens,
            step.content_tokens,
            step.reasoning_tokens_estimated,
        )
        lines.extend(
            [
                "",
                f"### {step.agent.upper()}",
                (
                    f"*load={step.load_time_s:.2f}s | ttft={_fmt_opt_s(step.ttft_s)} | "
                    f"first_txt={_fmt_opt_s(step.first_content_s)} | gen={step.elapsed_s:.2f}s | "
                    f"{step_tok} | {step.tok_per_s:.1f} tok/s | finish={step.finish_reason or 'n/a'}*"
                ),
            ]
        )
        if step.sandbox_info:
            si = step.sandbox_info
            lines.append(
                f"*sandbox: backend={si.get('backend')} | status={si.get('status')} | "
                f"exit={si.get('exit_code')} | probe_tok={si.get('probe_tokens')} | "
                f"log={si.get('log_path', 'n/a')}*"
            )
        if step.cache_info:
            ci = step.cache_info
            lines.append(
                f"*cache: recalled={ci.get('recalled_count', 0)} "
                f"({ci.get('recall_mode', 'n/a')}) | "
                f"stored={ci.get('stored_status', 'n/a')} "
                f"trust={ci.get('trust', 'n/a')} key={ci.get('key', 'n/a')}*"
            )
        if step.delegation_info:
            di = step.delegation_info
            lines.append(
                f"*delegation: apollo -> {di.get('specialist')} | "
                f"pass1_tok={di.get('pass1_tokens')} | "
                f"spec_tok={di.get('specialist_tokens')} | "
                f"spec_trust={di.get('specialist_cache_trust', 'n/a')}*"
            )
        if step.artemis_info:
            ai = step.artemis_info
            lines.append(
                f"*artemis: status={ai.get('status')} | "
                f"attempts={ai.get('attempts')}/{ai.get('max_attempts')} | "
                f"checks={ai.get('initial_checks')}->{ai.get('final_checks')} | "
                f"stop={ai.get('stop_reason', 'n/a')}*"
            )
        lines.extend(["", step.text.rstrip()])
    if error:
        lines.extend(["", f"**ERROR:** `{error}`"])
    lines.extend(["", "---", ""])

    with md_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines))


def confirm_sequence(plan: router.RoutePlan) -> list[str] | None:
    """Confirm or override low-confidence or oversized explicit routes (or --confirm-all)."""
    try:
        raw = input(
            f"Run {plan.agent_sequence}? [y/N or comma-separated agent override]: "
        ).strip()
    except EOFError:
        print("No stdin available for confirmation; cancelled.")
        return None

    if not raw or raw.lower() in ("n", "no"):
        return None
    if raw.lower() in ("y", "yes"):
        return list(plan.agent_sequence)

    override: list[str] = []
    for token in raw.split(","):
        name = token.strip().lower().lstrip("@")
        if not name:
            continue
        if name == "gaia" or name not in AGENTS:
            raise ValueError(
                f"Invalid override agent: {name!r} (valid: {sorted(router.TARGET_AGENTS)})"
            )
        if name not in override:
            override.append(name)
    if not override:
        return None
    return override


def execute_plan(
    client: LMStudioClient,
    plan: router.RoutePlan,
    attachments: list[Attachment],
    *,
    raw_input: str,
    logs_dir: Path = LOGS_DIR,
    stream_print: bool = True,
    use_streaming: bool = True,
    sandbox_mode: SandboxMode = "off",
    sandbox_config: sandbox.SandboxConfig | None = None,
    rag_mode: RagMode = "off",
    rag_store: eleuthia.EleuthiaStore | None = None,
    rag_db_path: Path | None = None,
    embed_client: eleuthia.EmbedClient | None = None,
    allow_delegation: bool = True,
    artemis_retries: int = artemis.DEFAULT_MAX_RETRIES,
) -> list[StepResult]:
    steps: list[StepResult] = []
    error_msg: str | None = None
    backend = resolve_sandbox_backend(sandbox_mode, config=sandbox_config)
    session_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    active_store = rag_store
    active_ec = embed_client
    owns_store = False
    owns_ec = False
    if rag_mode != "off":
        try:
            if active_store is None:
                active_store = eleuthia.EleuthiaStore(rag_db_path or eleuthia.DEFAULT_DB_PATH)
                owns_store = True
            if rag_mode == "hybrid" and active_ec is None:
                active_ec = eleuthia.EmbedClient()
                owns_ec = True
        except (sqlite3.Error, OSError, ValueError) as exc:
            if stream_print:
                print(
                    f"  [ELEUTHIA WARN] cache unavailable ({type(exc).__name__}: {exc})",
                    flush=True,
                )
    try:
        for idx, agent_name in enumerate(plan.agent_sequence):
            profile = AGENTS[agent_name]
            system_prompt = load_prompt(profile)
            timeout_s = AGENT_TIMEOUTS_S.get(agent_name, DEFAULT_TIMEOUT_S)

            if stream_print:
                print(
                    f"\n[{agent_name.upper()}] step {idx + 1}/{len(plan.agent_sequence)} "
                    f"(timeout={timeout_s:.0f}s)...",
                    flush=True,
                )

            sandbox_context: str | None = None
            sandbox_info: dict[str, Any] | None = None
            if backend is not None and agent_name in SANDBOX_AGENTS:
                sandbox_context, sandbox_info = _run_hades_sandbox_pass(
                    client,
                    backend,
                    plan,
                    attachments,
                    steps,
                    timeout_s=timeout_s,
                    stream_print=stream_print,
                    use_streaming=use_streaming,
                    sandbox_config=sandbox_config,
                )

            rag_context: str | None = None
            cache_info: dict[str, Any] = {}
            if active_store is not None and rag_mode != "off":
                try:
                    req_for_rag = re.sub(
                        r"^(?:@(?:"
                        + "|".join(re.escape(a) for a in sorted(router.TARGET_AGENTS))
                        + r")\b\s*)+",
                        "",
                        plan.original_request,
                        flags=re.IGNORECASE,
                    ).strip()
                    rag_query = f"{plan.objective_en}\n{req_for_rag[:500]}".strip()
                    raw_search = active_store.search(
                        rag_query,
                        embed_client=active_ec,
                        target_agent=agent_name,
                        limit=RAG_AUTO_LIMIT + len(steps),
                        fts_only=(rag_mode == "fts"),
                        allow_fts_fallback=True,
                        min_cosine=eleuthia.DEFAULT_MIN_COSINE,
                        min_bm25=eleuthia.DEFAULT_MIN_BM25,
                        include_test_runs=False,
                    )
                    recalled_hits = [
                        h for h in raw_search.hits
                        if h.entry.session_id != session_id
                    ][:RAG_AUTO_LIMIT]
                    rag_context = (
                        eleuthia.format_context_block(
                            recalled_hits, max_chars=MAX_RAG_CONTEXT_CHARS
                        )
                        or None
                    )
                    cache_info = {
                        "recall_mode": raw_search.mode,
                        "recalled_count": len(recalled_hits),
                        "recalled_keys": [h.entry.key for h in recalled_hits],
                        "embed_error": raw_search.embed_error,
                    }
                    if stream_print:
                        fb = (
                            f" (embed fallback: {raw_search.embed_error})"
                            if raw_search.embed_error
                            else ""
                        )
                        print(
                            f"  [ELEUTHIA] recalled {len(recalled_hits)} hit(s) "
                            f"(mode={raw_search.mode}){fb}",
                            flush=True,
                        )
                except (sqlite3.Error, OSError, ValueError, RuntimeError, httpx.HTTPError) as exc:
                    cache_info = {"recall_error": f"{type(exc).__name__}: {exc}"}
                    if stream_print:
                        print(
                            f"  [ELEUTHIA WARN] recall skipped ({type(exc).__name__}: {exc})",
                            flush=True,
                        )

            user_prompt = build_specialist_prompt(
                plan,
                attachments,
                steps,
                idx,
                sandbox_context=sandbox_context,
                rag_context=rag_context,
            )

            thinking_shown = False
            printed_any_content = False
            last_char = ""

            def _on_reasoning(_chunk: str) -> None:
                nonlocal thinking_shown
                if not thinking_shown:
                    print("  [thinking...]", flush=True)
                    thinking_shown = True

            def _on_content(chunk: str) -> None:
                nonlocal printed_any_content, last_char
                if not printed_any_content:
                    print()
                    printed_any_content = True
                print(chunk, end="", flush=True)
                last_char = chunk[-1]

            try:
                resp = client.chat(
                    agent=profile,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    timeout_s=timeout_s,
                    stream=use_streaming,
                    on_delta=_on_content if (stream_print and use_streaming) else None,
                    on_reasoning_delta=_on_reasoning if (stream_print and use_streaming) else None,
                )
            except BaseException:
                if stream_print and printed_any_content and last_char != "\n":
                    print()
                raise

            step = StepResult(
                agent=agent_name,
                text=resp.text,
                load_time_s=float(resp.load_time_s or 0.0),
                elapsed_s=resp.elapsed_s,
                completion_tokens=resp.completion_tokens,
                tok_per_s=resp.tok_per_s,
                prompt_tokens=resp.prompt_tokens,
                reasoning_tokens=resp.reasoning_tokens,
                content_tokens=resp.content_tokens,
                reasoning_tokens_estimated=resp.reasoning_tokens_estimated,
                ttft_s=resp.ttft_s,
                first_content_s=resp.first_content_s,
                finish_reason=resp.finish_reason,
                reasoning_chars=len(resp.reasoning_text),
                sandbox_info=sandbox_info,
                cache_info=cache_info or None,
            )
            if stream_print and printed_any_content and last_char != "\n":
                print()
                last_char = "\n"
            if allow_delegation and agent_name == "apollo":
                consult = extract_consult_request(step.text)
                if consult is not None:
                    spec_name, spec_question = consult
                    step, printed_any_content, last_char = _run_apollo_delegation(
                        client=client,
                        plan=plan,
                        apollo_step=step,
                        specialist=spec_name,
                        question=spec_question,
                        attachments=attachments,
                        prior_outputs=steps,
                        rag_context=rag_context,
                        rag_mode=rag_mode,
                        active_store=active_store,
                        active_ec=active_ec,
                        session_id=session_id,
                        step_index=idx,
                        backend=backend,
                        sandbox_config=sandbox_config,
                        timeout_s=timeout_s,
                        stream_print=stream_print,
                        use_streaming=use_streaming,
                    )
            if agent_name in ARTEMIS_AGENTS:
                if artemis_retries <= 0:
                    step = replace(
                        step,
                        artemis_info={"status": "disabled", "attempts": 0, "max_attempts": 1, "retries_used": 0},
                    )
                elif backend is None:
                    if artemis.extract_python_code(step.text) is not None:
                        step = replace(
                            step,
                            artemis_info={
                                "status": "sandbox_off",
                                "attempts": 0,
                                "max_attempts": 1 + artemis_retries,
                                "retries_used": 0,
                            },
                        )
                        if stream_print:
                            print(
                                "  [ARTEMIS] skipped (sandbox=off; pass --sandbox docker or subprocess to verify).",
                                flush=True,
                            )
                else:
                    step, art_printed, art_last = _run_hephaestus_artemis_pass(
                        client=client,
                        backend=backend,
                        plan=plan,
                        initial_step=step,
                        attachments=attachments,
                        sandbox_config=sandbox_config,
                        timeout_s=timeout_s,
                        artemis_retries=artemis_retries,
                        stream_print=stream_print,
                        use_streaming=use_streaming,
                    )
                    if art_printed:
                        printed_any_content = True
                        last_char = art_last
            if active_store is not None and rag_mode != "off" and step.text.strip():
                try:
                    rec = _build_cache_record(plan, step, session_id, idx)
                    eid, st = active_store.put(
                        **rec,
                        embed_client=active_ec if rag_mode == "hybrid" else None,
                        allow_deferred_embed=True,
                    )
                    cache_info.update(
                        {
                            "stored_id": eid,
                            "stored_status": st,
                            "trust": rec["trust"],
                            "namespace": rec["namespace"],
                            "key": rec["key"],
                        }
                    )
                    step = replace(step, cache_info=cache_info)
                    if stream_print:
                        print(
                            f"  [ELEUTHIA] cached id={eid} ({st}, "
                            f"trust={rec['trust']}, key={rec['key']})",
                            flush=True,
                        )
                except (sqlite3.Error, OSError, ValueError, RuntimeError, httpx.HTTPError) as exc:
                    cache_info["store_error"] = f"{type(exc).__name__}: {exc}"
                    step = replace(step, cache_info=cache_info)
                    if stream_print:
                        print(
                            f"  [ELEUTHIA WARN] cache write skipped ({type(exc).__name__}: {exc})",
                            flush=True,
                        )
            steps.append(step)

            if stream_print:
                if printed_any_content:
                    if last_char != "\n":
                        print()
                elif step.text:
                    print()
                    print(step.text.rstrip())

                tok_info = _fmt_tok_breakdown(
                    step.completion_tokens,
                    step.reasoning_tokens,
                    step.content_tokens,
                    step.reasoning_tokens_estimated,
                )
                print(
                    f"[{agent_name.upper()}] load={step.load_time_s:.2f}s | "
                    f"ttft={_fmt_opt_s(step.ttft_s)} | first_txt={_fmt_opt_s(step.first_content_s)} | "
                    f"gen={step.elapsed_s:.2f}s | {tok_info} | {step.tok_per_s:.1f} tok/s | "
                    f"finish={step.finish_reason or 'n/a'}"
                )
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if owns_ec and active_ec is not None:
            active_ec.close()
        if owns_store and active_store is not None:
            active_store.close()
        append_logs(
            logs_dir=logs_dir,
            raw_input=raw_input,
            plan=plan,
            attachments=attachments,
            steps=steps,
            error=error_msg,
            sandbox_mode=sandbox_mode,
            rag_mode=rag_mode,
        )
    return steps


def print_help() -> None:
    print(
        "\nCommands:\n"
        "  @elisabet | @hephaestus | @minerva | @hades | @apollo | @poseidon <prompt>\n"
        "      Direct route (skips GAIA). Supports chaining, e.g. @hephaestus @hades ...\n"
        f"      (Chaining more than {router.MAX_EXPLICIT_AGENTS} agents asks for confirmation.)\n"
        "  @file path   or   @file \"path with spaces\"\n"
        f"      Attach a UTF-8 file (max {MAX_ATTACHMENT_BYTES} bytes) to specialist prompts.\n"
        "  :sandbox [off|auto|docker|subprocess]\n"
        "      Show or change two-pass HADES sandbox execution mode.\n"
        "  :rag [off|fts|hybrid]\n"
        "      Show or change ELEUTHIA inter-agent cache mode.\n"
        "  :recall <query>\n"
        "      Search ELEUTHIA cache without calling an LLM.\n"
        "  :remember [key |] <title> | <content>\n"
        "      Save a user fact (trust=fact) into ELEUTHIA cache.\n"
        "  :cache [stats|prune|backfill]\n"
        "      Inspect or maintain ELEUTHIA SQLite cache.\n"
        "  :index <path> [--tag NAME] [--fts-only] [--include-logs]\n"
        "      Chunk and index local docs/code into ELEUTHIA (trust=artifact).\n"
        "  :agents   Show configured agents and context lengths.\n"
        "  :unload   Unload the currently loaded model from VRAM.\n"
        "  :help     Show this help.\n"
        "  exit / quit / :q   Unload model and exit.\n"
    )


def print_agents() -> None:
    print("\nConfigured agents:")
    for name, profile in AGENTS.items():
        spec = MODELS[profile.model_ref]
        print(
            f"  {name:<11} -> {spec.model_key} "
            f"(ctx={spec.context_length}, temp={profile.temperature})"
        )
    print()


def handle_input(
    client: LMStudioClient,
    raw_input: str,
    *,
    confirm_all: bool,
    sandbox_mode: SandboxMode = "off",
    rag_mode: RagMode = "off",
    rag_store: eleuthia.EleuthiaStore | None = None,
    rag_db_path: Path | None = None,
    allow_delegation: bool = True,
    artemis_retries: int = artemis.DEFAULT_MAX_RETRIES,
) -> None:
    cleaned, attachments = extract_attachments(raw_input)
    routing_text = build_routing_text(cleaned, attachments)
    plan = router.route(client, routing_text, stream=True)

    if plan.mode == "gaia":
        gaia_tok = _fmt_tok_breakdown(
            plan.completion_tokens,
            plan.reasoning_tokens,
            plan.content_tokens,
            plan.reasoning_tokens_estimated,
        )
        print(
            f"\n[GAIA] -> {plan.agent_sequence} | conf={plan.confidence} | "
            f"load={plan.load_time_s:.2f}s | ttft={_fmt_opt_s(plan.ttft_s)} | "
            f"first_txt={_fmt_opt_s(plan.first_content_s)} | gen={plan.elapsed_s:.2f}s | "
            f"{gaia_tok} | {plan.tok_per_s:.1f} tok/s | finish={plan.finish_reason or 'n/a'}\n"
            f"       reason: {plan.reason}\n"
            f"       obj_en: {plan.objective_en}"
        )
    else:
        print(f"\n[ROUTE] -> {plan.agent_sequence} ({plan.reason})")

    if attachments:
        print(
            "       files: "
            + ", ".join(f"{a.path.name} ({a.size_bytes} B)" for a in attachments)
        )

    if plan.needs_confirmation or confirm_all:
        chosen = confirm_sequence(plan)
        if chosen is None:
            print("Cancelled.")
            return
        if chosen != plan.agent_sequence:
            plan = replace(
                plan,
                agent_sequence=chosen,
                reason=f"User override (original: {plan.agent_sequence})",
                needs_confirmation=False,
            )

    execute_plan(
        client,
        plan,
        attachments,
        raw_input=raw_input,
        sandbox_mode=sandbox_mode,
        rag_mode=rag_mode,
        rag_store=rag_store,
        rag_db_path=rag_db_path,
        allow_delegation=allow_delegation,
        artemis_retries=artemis_retries,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project GAIA CLI Orchestrator")
    parser.add_argument("--once", help="Run a single request and exit.")
    parser.add_argument(
        "--confirm-all",
        action="store_true",
        help="Ask for confirmation before every routed execution.",
    )
    parser.add_argument(
        "--sandbox",
        choices=SANDBOX_MODES,
        default="off",
        help="Two-pass HADES sandbox mode (default: off).",
    )
    parser.add_argument(
        "--rag",
        choices=RAG_MODES,
        default="hybrid",
        help="ELEUTHIA inter-agent cache mode (default: hybrid).",
    )
    parser.add_argument(
        "--rag-db",
        default=str(eleuthia.DEFAULT_DB_PATH),
        help="Path to ELEUTHIA SQLite database.",
    )
    parser.add_argument(
        "--no-delegate",
        action="store_true",
        help="Disable APOLLO [CONSULT_SPECIALIST: ...] delegation loop.",
    )
    parser.add_argument(
        "--artemis-retries",
        type=int,
        default=artemis.DEFAULT_MAX_RETRIES,
        help="Max automatic HEPHAESTUS sandbox repair retries when --sandbox is active (0 disables; default: 2).",
    )
    parsed = parser.parse_args(argv)
    if not (0 <= parsed.artemis_retries <= 5):
        parser.error("--artemis-retries must be between 0 and 5.")
    return parsed


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    args = parse_args()
    sandbox_mode: SandboxMode = args.sandbox
    rag_mode: RagMode = args.rag
    rag_db_path = Path(args.rag_db)
    allow_delegation = not args.no_delegate
    artemis_retries = args.artemis_retries
    validate_prompts(list(AGENTS.values()))

    try:
        initial_backend = resolve_sandbox_backend(sandbox_mode)
    except RuntimeError as exc:
        print(f"[ERROR] {exc}")
        sys.exit(1)

    needs_cli_unload = False

    with LMStudioClient() as client, eleuthia.EleuthiaStore(rag_db_path) as rag_store:
        try:
            verify_server_models(client)
            sbx_label = initial_backend.name if initial_backend is not None else "off"
            print(
                f"GAIA Orchestrator ready (sandbox={sandbox_mode} -> {sbx_label}, "
                f"rag={rag_mode}, delegate={'on' if allow_delegation else 'off'}, artemis={artemis_retries}). "
                "Type :help for commands, exit to quit."
            )

            if args.once is not None:
                try:
                    handle_input(
                        client,
                        args.once,
                        confirm_all=args.confirm_all,
                        sandbox_mode=sandbox_mode,
                        rag_mode=rag_mode,
                        rag_store=rag_store,
                        rag_db_path=rag_db_path,
                        allow_delegation=allow_delegation,
                        artemis_retries=artemis_retries,
                    )
                except (ValueError, OSError, RuntimeError, httpx.HTTPError) as exc:
                    needs_cli_unload = True
                    print(f"[ERROR] {type(exc).__name__}: {exc}")
                    sys.exit(1)
                return

            while True:
                try:
                    raw = input("\ngaia> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nExiting...")
                    break

                if not raw:
                    continue
                low = raw.lower()
                if low in _EXIT_COMMANDS:
                    break
                if low == ":help":
                    print_help()
                    continue
                if low == ":agents":
                    print_agents()
                    continue
                if low == ":unload":
                    client.unload_model()
                    print("Unload requested.")
                    continue
                if low == ":sandbox" or low.startswith(":sandbox "):
                    parts = low.split()
                    if len(parts) == 1:
                        active = resolve_sandbox_backend(sandbox_mode) if sandbox_mode != "off" else None
                        label = active.name if active is not None else "off"
                        print(f"Sandbox mode: {sandbox_mode} (resolved: {label})")
                        continue
                    candidate = parts[1]
                    if candidate not in SANDBOX_MODES:
                        print(f"Invalid sandbox mode: {candidate!r} (valid: {', '.join(SANDBOX_MODES)})")
                        continue
                    try:
                        resolved = resolve_sandbox_backend(candidate)  # type: ignore[arg-type]
                    except RuntimeError as exc:
                        print(f"[ERROR] {exc}")
                        continue
                    sandbox_mode = candidate  # type: ignore[assignment]
                    label = resolved.name if resolved is not None else "off"
                    print(f"Sandbox mode set to {sandbox_mode} (resolved: {label}).")
                    continue
                if low == ":rag" or low.startswith(":rag "):
                    parts = low.split()
                    if len(parts) == 1:
                        print(f"RAG mode: {rag_mode} (db: {rag_db_path})")
                        continue
                    candidate = parts[1]
                    if candidate not in RAG_MODES:
                        print(f"Invalid RAG mode: {candidate!r} (valid: {', '.join(RAG_MODES)})")
                        continue
                    rag_mode = candidate  # type: ignore[assignment]
                    print(f"RAG mode set to {rag_mode}.")
                    continue
                if low.startswith(":recall "):
                    query = raw[len(":recall "):].strip()
                    if not query:
                        print("Usage: :recall <query>")
                        continue
                    if rag_mode == "hybrid":
                        with eleuthia.EmbedClient() as ec:
                            res = rag_store.search(query, embed_client=ec, limit=6, allow_fts_fallback=True)
                    else:
                        res = rag_store.search(query, fts_only=True, limit=6)
                    _print_recall_results(res)
                    continue
                if low.startswith(":remember "):
                    try:
                        _handle_remember_cmd(rag_store, raw[len(":remember "):].strip(), rag_mode=rag_mode)
                    except (sqlite3.Error, ValueError, OSError) as exc:
                        print(f"[ERROR] {type(exc).__name__}: {exc}")
                    continue
                if low.startswith(":index "):
                    try:
                        opts = _parse_index_args(raw[len(":index "):].strip())
                        if rag_mode == "hybrid" and not opts["fts_only"]:
                            with eleuthia.EmbedClient() as ec:
                                rep = eleuthia_index.index_path(
                                    rag_store,
                                    opts["path"],
                                    tag=opts["tag"],
                                    embed_client=ec,
                                    include_logs=opts["include_logs"],
                                )
                        else:
                            rep = eleuthia_index.index_path(
                                rag_store,
                                opts["path"],
                                tag=opts["tag"],
                                embed_client=None,
                                include_logs=opts["include_logs"],
                            )
                        print(
                            f"[ELEUTHIA:INDEX] tag={rep.tag} | files={rep.files_indexed} "
                            f"| ins={rep.chunks_inserted} upd={rep.chunks_updated} "
                            f"hit={rep.chunks_cache_hit} def={rep.chunks_deferred} "
                            f"pruned={rep.chunks_pruned} | skip_sens={rep.files_skipped_sensitive} "
                            f"skip_bin={rep.files_skipped_binary} skip_sz={rep.files_skipped_size}"
                        )
                    except (ValueError, OSError, sqlite3.Error, RuntimeError, httpx.HTTPError) as exc:
                        print(f"[ERROR] {type(exc).__name__}: {exc}")
                    continue
                if low == ":cache" or low.startswith(":cache "):
                    subcmd = low.split()[1] if len(low.split()) > 1 else "stats"
                    if subcmd == "stats":
                        print(json.dumps(rag_store.stats(), indent=2, ensure_ascii=False))
                    elif subcmd == "prune":
                        print(f"Pruned {rag_store.prune_expired()} expired entries.")
                    elif subcmd == "backfill":
                        try:
                            with eleuthia.EmbedClient() as ec:
                                print(f"Backfilled {rag_store.backfill_embeddings(ec)} entries.")
                        except (httpx.HTTPError, RuntimeError, ValueError) as exc:
                            print(f"[ERROR] {type(exc).__name__}: {exc}")
                    else:
                        print("Usage: :cache [stats|prune|backfill]")
                    continue

                try:
                    handle_input(
                        client,
                        raw,
                        confirm_all=args.confirm_all,
                        sandbox_mode=sandbox_mode,
                        rag_mode=rag_mode,
                        rag_store=rag_store,
                        rag_db_path=rag_db_path,
                        allow_delegation=allow_delegation,
                        artemis_retries=artemis_retries,
                    )
                except KeyboardInterrupt:
                    needs_cli_unload = True
                    print("\n[INTERRUPTED] Turn aborted.")
                except (ValueError, OSError, RuntimeError, httpx.HTTPError) as exc:
                    needs_cli_unload = True
                    print(f"[ERROR] {type(exc).__name__}: {exc}")
        finally:
            unload_target = client.loaded_instance_id or client.loaded_model_key
            try:
                client.unload_model()
                needs_cli_unload = False
            except Exception as exc:
                needs_cli_unload = True
                print(f"[WARN] unload_model failed: {type(exc).__name__}: {exc}")
            if needs_cli_unload:
                if unload_target:
                    print(f"[WARN] attempting targeted CLI unload: {unload_target}")
                    subprocess.run(["lms", "unload", unload_target], check=False)
                else:
                    print(
                        "[WARN] no tracked LLM identifier to unload; skipping 'lms unload --all' "
                        "to keep any embedding model resident (check `lms ps`)."
                    )


if __name__ == "__main__":
    main()