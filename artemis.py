from __future__ import annotations

import ast
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
import sys
from typing import Any

import sandbox

DEFAULT_MAX_RETRIES = 2
MAX_CODE_BYTES = 64_000
MAX_FEEDBACK_CODE_CHARS = 12_000
MAX_FEEDBACK_TAIL_CHARS = 2_000

_FENCED_BLOCK_RE = re.compile(r"```([^\r\n`]*)\r?\n(.*?)```", re.DOTALL)
_CHECK_FUNC_NAME_RE = re.compile(r"^(?:_?test_|test$|check_|verify_|self_test)", re.IGNORECASE)
_MISSING_MOD_RE = re.compile(r"ModuleNotFoundError:\s*No module named ['\"]([^'\"]+)['\"]")
_EXC_LINE_RE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Exit|Failure)\b.*|^FAILED\s*\("
)


@dataclass(frozen=True)
class AstAnalysis:
    ok: bool
    syntax_error: str | None = None
    syntax_line: int | None = None
    syntax_text: str | None = None
    has_checks: bool = False
    check_count: int = 0
    check_kinds: tuple[str, ...] = ()
    uncalled_test_funcs: tuple[str, ...] = ()
    needs_unittest_runner: bool = False
    static_warnings: tuple[str, ...] = ()
    top_defs: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class RetryResponse:
    text: str
    elapsed_s: float = 0.0
    completion_tokens: int = 0
    step_obj: Any = None


@dataclass(frozen=True)
class ArtemisOutcome:
    final_text: str
    final_step_obj: Any
    did_retry: bool
    artemis_info: dict[str, Any]
    sandbox_info: dict[str, Any] | None


def _norm_code_sha(code: str) -> str:
    norm = "\n".join(line.rstrip() for line in code.strip().splitlines())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _is_main_guard(node: ast.stmt) -> bool:
    if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
        return False
    cmp = node.test
    if len(cmp.ops) != 1 or not isinstance(cmp.ops[0], ast.Eq) or len(cmp.comparators) != 1:
        return False
    left, right = cmp.left, cmp.comparators[0]
    return (
        isinstance(left, ast.Name)
        and left.id == "__name__"
        and isinstance(right, ast.Constant)
        and right.value == "__main__"
    ) or (
        isinstance(right, ast.Name)
        and right.id == "__name__"
        and isinstance(left, ast.Constant)
        and left.value == "__main__"
    )


def _is_zero_arg_sync_func(node: ast.FunctionDef) -> bool:
    args = node.args
    if args.vararg or args.kwarg:
        return False
    pos_total = len(args.posonlyargs) + len(args.args)
    if pos_total > len(args.defaults):
        return False
    for kw_default in args.kw_defaults:
        if kw_default is None:
            return False
    return True


def _is_testcase_class(node: ast.ClassDef) -> bool:
    for base in node.bases:
        if isinstance(base, ast.Name) and base.id == "TestCase":
            return True
        if isinstance(base, ast.Attribute) and base.attr == "TestCase":
            return True
    return False


def _has_assert_node(body: list[ast.stmt]) -> bool:
    stack: list[ast.AST] = list(body)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(cur, ast.Assert):
            return True
        stack.extend(ast.iter_child_nodes(cur))
    return False


def _count_assert_and_ut_checks(body: list[ast.stmt], *, in_testcase: bool = False) -> int:
    count = 0
    stack: list[ast.AST] = list(body)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(cur, ast.Assert):
            count += 1
        elif (
            in_testcase
            and isinstance(cur, ast.Call)
            and isinstance(cur.func, ast.Attribute)
            and cur.func.attr.startswith("assert")
        ):
            count += 1
        stack.extend(ast.iter_child_nodes(cur))
    return count


def _collect_direct_calls(nodes: list[ast.AST]) -> set[str]:
    names: set[str] = set()
    stack: list[ast.AST] = list(nodes)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(cur, ast.Call) and isinstance(cur.func, ast.Name):
            names.add(cur.func.id)
        stack.extend(ast.iter_child_nodes(cur))
    return names


def _detect_unittest_main_call(tree: ast.Module) -> bool:
    ut_aliases: set[str] = set()
    main_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "unittest":
                    ut_aliases.add(alias.asname or "unittest")
        elif isinstance(node, ast.ImportFrom) and node.module == "unittest":
            for alias in node.names:
                if alias.name == "main":
                    main_aliases.add(alias.asname or "main")
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "main"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in ut_aliases
        ):
            return True
        if isinstance(node.func, ast.Name) and node.func.id in main_aliases:
            return True
    return False


def analyze_python(code: str) -> AstAnalysis:
    try:
        tree = ast.parse(code, filename="artemis_check.py")
    except SyntaxError as exc:
        return AstAnalysis(
            ok=False,
            syntax_error=f"{type(exc).__name__}: {exc.msg}",
            syntax_line=exc.lineno,
            syntax_text=(exc.text or "").rstrip() or None,
        )

    top_defs: set[str] = set()
    sync_funcs: dict[str, ast.FunctionDef] = {}
    func_calls: dict[str, set[str]] = {}
    module_level_stmts: list[ast.stmt] = []
    static_warnings: list[str] = []
    testcase_methods = 0
    ut_checks = 0

    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            top_defs.add(stmt.name)
            sync_funcs[stmt.name] = stmt
            func_calls[stmt.name] = _collect_direct_calls(stmt.body)
            if not _CHECK_FUNC_NAME_RE.match(stmt.name) and _has_assert_node(stmt.body):
                static_warnings.append(
                    f"non-test function '{stmt.name}' uses assert (stripped under python -O)"
                )
        elif isinstance(stmt, ast.AsyncFunctionDef):
            top_defs.add(stmt.name)
            if not _CHECK_FUNC_NAME_RE.match(stmt.name) and _has_assert_node(stmt.body):
                static_warnings.append(
                    f"non-test function '{stmt.name}' uses assert (stripped under python -O)"
                )
        elif isinstance(stmt, ast.ClassDef):
            top_defs.add(stmt.name)
            is_tc = _is_testcase_class(stmt)
            for item in stmt.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if is_tc and item.name.startswith("test"):
                        testcase_methods += 1
                        ut_checks += _count_assert_and_ut_checks(item.body, in_testcase=True)
                    elif not is_tc and not _CHECK_FUNC_NAME_RE.match(item.name) and _has_assert_node(item.body):
                        static_warnings.append(
                            f"non-test method '{stmt.name}.{item.name}' uses assert (stripped under python -O)"
                        )
        else:
            module_level_stmts.append(stmt)
            if _is_main_guard(stmt) and isinstance(stmt, ast.If):
                module_level_stmts.extend(stmt.body)

    mod_calls = _collect_direct_calls(module_level_stmts)
    reachable: set[str] = set()
    q: deque[str] = deque(c for c in mod_calls if c in func_calls)
    while q:
        fn = q.popleft()
        if fn in reachable:
            continue
        reachable.add(fn)
        for nxt in func_calls.get(fn, ()):
            if nxt in func_calls and nxt not in reachable:
                q.append(nxt)

    check_kinds: list[str] = []
    check_count = 0

    top_asserts = _count_assert_and_ut_checks(module_level_stmts, in_testcase=False)
    if top_asserts > 0:
        check_kinds.append("top_level_assert")
        check_count += top_asserts

    uncalled_tests: list[str] = []
    for name, fnode in sync_funcs.items():
        if name.startswith("test_") or name == "test":
            cnt = _count_assert_and_ut_checks(fnode.body, in_testcase=False)
            if name in reachable:
                if "test_func" not in check_kinds:
                    check_kinds.append("test_func")
                check_count += 1 + cnt
            elif _is_zero_arg_sync_func(fnode):
                uncalled_tests.append(name)
                if "test_func_harness" not in check_kinds:
                    check_kinds.append("test_func_harness")
                check_count += 1 + cnt
        elif name in reachable and _CHECK_FUNC_NAME_RE.match(name):
            cnt = _count_assert_and_ut_checks(fnode.body, in_testcase=False)
            if cnt > 0:
                if "called_check_func" not in check_kinds:
                    check_kinds.append("called_check_func")
                check_count += cnt

    needs_ut_runner = False
    if testcase_methods > 0:
        check_kinds.append("unittest")
        check_count += testcase_methods + ut_checks
        needs_ut_runner = not _detect_unittest_main_call(tree)

    return AstAnalysis(
        ok=True,
        has_checks=bool(check_kinds),
        check_count=check_count,
        check_kinds=tuple(check_kinds),
        uncalled_test_funcs=tuple(uncalled_tests),
        needs_unittest_runner=needs_ut_runner,
        static_warnings=tuple(static_warnings),
        top_defs=frozenset(top_defs),
    )


def _looks_like_python_unlabeled(block: str) -> bool:
    try:
        tree = ast.parse(block)
    except SyntaxError:
        return False
    return any(
        isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom, ast.Assert))
        for n in tree.body
    )


def extract_python_code(text: str) -> str | None:
    """Extract the runnable Python block (joining a trailing test-only block when appropriate)."""
    if not text or "```" not in text:
        return None
    py_blocks: list[str] = []
    generic_py_blocks: list[str] = []
    for match in _FENCED_BLOCK_RE.finditer(text):
        lang = match.group(1).strip().lower()
        body = match.group(2).strip()
        if not body:
            continue
        if lang in ("python", "py", "python3"):
            py_blocks.append(body)
        elif not lang and _looks_like_python_unlabeled(body):
            generic_py_blocks.append(body)

    candidates = py_blocks or generic_py_blocks
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    last = candidates[-1]
    last_an = analyze_python(last)
    if last_an.ok and last_an.has_checks:
        non_test_last = {d for d in last_an.top_defs if not (d.startswith("test_") or d == "test")}
        if non_test_last:
            return last
        for prev in reversed(candidates[:-1]):
            prev_an = analyze_python(prev)
            if prev_an.ok and any(not (d.startswith("test_") or d == "test") for d in prev_an.top_defs):
                return f"{prev}\n\n# --- ARTEMIS joined test block ---\n{last}"
        return last

    # Prefer latest block that contains checks; otherwise latest block.
    for blk in reversed(candidates):
        an = analyze_python(blk)
        if an.ok and an.has_checks:
            return blk
    return candidates[-1]


def _append_auto_harness(code: str, analysis: AstAnalysis) -> tuple[str, bool]:
    lines: list[str] = []
    if analysis.uncalled_test_funcs:
        fn_list = ", ".join(analysis.uncalled_test_funcs)
        lines.extend(
            [
                f"    _artemis_funcs = [{fn_list}]",
                "    for _fn in _artemis_funcs:",
                "        _fn()",
                '    print(f"[ARTEMIS_HARNESS] ran {len(_artemis_funcs)} test function(s)")',
            ]
        )
    if analysis.needs_unittest_runner:
        lines.extend(
            [
                "    import unittest as _artemis_ut",
                "    _artemis_res = _artemis_ut.main(exit=False, verbosity=2)",
                "    if _artemis_res.result.testsRun == 0:",
                '        raise SystemExit("ARTEMIS: 0 unittest tests ran")',
                "    if not _artemis_res.result.wasSuccessful():",
                "        raise SystemExit(1)",
            ]
        )
    if not lines:
        return code, False
    harness = "\n\n# --- ARTEMIS auto-runner ---\nif __name__ == '__main__':\n" + "\n".join(lines) + "\n"
    return code.rstrip() + harness, True


def _extract_missing_dep(stderr_tail: str) -> str | None:
    if not stderr_tail:
        return None
    m = _MISSING_MOD_RE.search(stderr_tail)
    if not m:
        return None
    return m.group(1).split(".")[0]


_TB_FRAME_RE = re.compile(r'^\s*File "([^"]+)", line (\d+)(?:, in ([^\r\n]+))?\s*$')
_TB_UNDERLINE_RE = re.compile(r"^[\^~\s]+$")
_STDLIB_PATH_RE = re.compile(
    r"(/lib/python\d|/python\d+/lib/|/site-packages/|/dist-packages/|<frozen )"
)


def _pick_exec_exc_line(stderr_tail: str, stdout_tail: str) -> str:
    picked = ""
    for stream in (stderr_tail, stdout_tail):
        lines = [ln.strip() for ln in stream.splitlines() if ln.strip()]
        for ln in reversed(lines):
            if _EXC_LINE_RE.match(ln):
                picked = ln
                break
        if picked:
            break
        if lines and not picked:
            picked = lines[-1]
    norm = re.sub(r"\bline \d+\b", "line N", picked)
    return re.sub(r"0x[0-9a-fA-F]+", "0xADDR", norm)[:160]


def _extract_tb_location(
    stderr_tail: str,
    stdout_tail: str = "",
    *,
    target_filename: str | None = None,
) -> tuple[str, int, str, str] | None:
    """Return (file_path, lineno, func_name, source_line) for the innermost user frame."""
    target_low = target_filename.lower() if target_filename else None
    marker = "Traceback (most recent call last):"
    for stream in (stderr_tail, stdout_tail):
        if not stream:
            continue
        chunk = stream.rsplit(marker, 1)[-1] if marker in stream else stream
        raw_lines = chunk.splitlines()
        frames: list[tuple[str, int, str, str, bool]] = []
        for idx, raw_ln in enumerate(raw_lines):
            m = _TB_FRAME_RE.match(raw_ln)
            if not m:
                continue
            fpath = m.group(1)
            lineno_s = m.group(2)
            func_name = (m.group(3) or "<module>").strip()
            src_line = ""
            if idx + 1 < len(raw_lines):
                nxt = raw_lines[idx + 1]
                nxt_s = nxt.strip()
                if (
                    nxt[:1].isspace()
                    and nxt_s
                    and not _TB_FRAME_RE.match(nxt)
                    and not _TB_UNDERLINE_RE.match(nxt_s)
                    and not nxt_s.startswith(marker)
                ):
                    src_line = re.sub(r"\s+", " ", nxt_s)
            p_norm = fpath.replace("\\", "/").lower()
            is_target = bool(
                target_low and (p_norm == target_low or p_norm.endswith("/" + target_low))
            )
            is_stdlib = (not is_target) and bool(_STDLIB_PATH_RE.search(p_norm))
            frames.append((fpath, int(lineno_s), func_name, src_line, is_stdlib))
        if frames:
            user_frames = [f for f in frames if not f[4]]
            chosen = user_frames[-1] if user_frames else frames[-1]
            return chosen[0], chosen[1], chosen[2], chosen[3]
    return None


def _format_tb_summary(
    exc_summary: str,
    tb_loc: tuple[str, int, str, str] | None,
    *,
    include_lineno: bool,
) -> str:
    if not tb_loc:
        return exc_summary[:280]
    _fpath, lineno, func_name, src_line = tb_loc
    loc = f"{func_name}:{lineno}" if include_lineno else func_name
    norm_src = re.sub(r"0x[0-9a-fA-F]+", "0xADDR", src_line)[:120]
    if norm_src:
        return f"{exc_summary} @ {loc} | {norm_src}"[:280]
    return f"{exc_summary} @ {loc}"[:280]


def _error_fingerprint(
    *,
    kind: str,
    exit_code: int | None,
    timed_out: bool,
    stderr_tail: str,
    stdout_tail: str,
    syntax_error: str | None = None,
    target_filename: str | None = None,
) -> tuple[str, int | None, bool, str]:
    if kind == "syntax":
        msg = (syntax_error or "SyntaxError").strip()
        msg = re.sub(r"\bline \d+\b", "line N", msg)[:160]
        return ("syntax", None, False, msg)
    if timed_out:
        return ("timeout", exit_code, True, "timed_out")

    norm = _pick_exec_exc_line(stderr_tail, stdout_tail)
    tb_loc = _extract_tb_location(stderr_tail, stdout_tail, target_filename=target_filename)
    fp_msg = _format_tb_summary(norm, tb_loc, include_lineno=False)
    return ("exec", exit_code, False, fp_msg)


def _clip(text: str, limit: int) -> str:
    clean = text.strip()
    if len(clean) <= limit:
        return clean
    return clean[:limit].rstrip() + "\n...[truncated]"


def _build_retry_prompt(
    *,
    attempt: int,
    max_attempts: int,
    backend_name: str,
    status: str,
    exit_code: int | None,
    timed_out: bool,
    log_name: str,
    error_details: str,
    static_warnings: tuple[str, ...],
    objective_en: str,
    original_request: str,
    attachment_blocks: list[str],
    prev_code: str,
    extra_hint: str = "",
) -> str:
    warn_line = "; ".join(static_warnings) if static_warnings else "none"
    parts = [
        f"[ARTEMIS SANDBOX FEEDBACK - ATTEMPT {attempt}/{max_attempts} FAILED]",
        f"Backend: {backend_name}",
        f"Status: {status}",
        f"Exit code: {exit_code}",
        f"Timed out: {timed_out}",
        f"Log file: {log_name}",
        f"Static warnings: {warn_line}",
        error_details,
        f"Objective (English): {objective_en}",
        f"Original request (verbatim):\n{original_request}",
    ]
    parts.extend(attachment_blocks)
    parts.append(
        "Previous submitted Python code (do NOT weaken or delete failing tests):\n"
        f"```python\n{_clip(prev_code, MAX_FEEDBACK_CODE_CHARS)}\n```"
    )
    hint_tail = f" {extra_hint.strip()}" if extra_hint.strip() else ""
    parts.append(
        "Task: Fix the root cause of the failure above while preserving every requirement "
        f"and test case.{hint_tail} Output the complete corrected Python implementation and "
        "runnable stdlib tests inside ONE fenced ```python ... ``` block. "
        "Do NOT emit tool-call XML blocks."
    )
    return "\n\n".join(parts)


def run_artemis_loop(
    *,
    backend: sandbox.SubprocessBackend | sandbox.DockerBackend,
    workspace: Path,
    initial_text: str,
    initial_step_obj: Any,
    objective_en: str,
    original_request: str,
    attachment_blocks: list[str],
    has_python_attachments: bool,
    staged_stems: set[str],
    invoke_retry: Callable[[str, int, int], RetryResponse],
    max_retries: int = DEFAULT_MAX_RETRIES,
    stream_print: bool = True,
) -> ArtemisOutcome:
    max_retries = max(0, int(max_retries))
    max_attempts = 1 + max_retries
    current_text = initial_text
    current_obj = initial_step_obj
    did_retry = False

    history: list[dict[str, Any]] = []
    seen_code_hashes: set[str] = set()
    prev_error_fp: tuple[str, int | None, bool, str] | None = None
    initial_checks: int | None = None
    final_checks: int | None = None
    all_warnings: list[str] = []
    total_retry_tokens = 0
    total_retry_elapsed_s = 0.0
    final_sbx_info: dict[str, Any] | None = None

    def _finish(status: str, stop_reason: str | None) -> ArtemisOutcome:
        decreased = (
            initial_checks is not None
            and final_checks is not None
            and final_checks < initial_checks
        )
        if decreased and stream_print:
            print(
                f"  [ARTEMIS WARN] check count decreased ({initial_checks} -> {final_checks}); "
                "review final tests carefully.",
                flush=True,
            )
        info: dict[str, Any] = {
            "status": status,
            "backend": backend.name,
            "workspace": str(workspace),
            "attempts": len(history),
            "max_attempts": max_attempts,
            "retries_used": sum(1 for h in history if h.get("is_retry")),
            "stop_reason": stop_reason,
            "initial_checks": initial_checks,
            "final_checks": final_checks,
            "check_count_decreased": decreased,
            "static_warnings": sorted(set(all_warnings)),
            "retry_tokens": total_retry_tokens,
            "retry_elapsed_s": round(total_retry_elapsed_s, 3),
            "history": history,
        }
        if final_sbx_info is not None:
            info["exit_code"] = final_sbx_info.get("exit_code")
            info["timed_out"] = final_sbx_info.get("timed_out")
            info["log_path"] = final_sbx_info.get("log_path")
        return ArtemisOutcome(
            final_text=current_text,
            final_step_obj=current_obj,
            did_retry=did_retry,
            artemis_info=info,
            sandbox_info=final_sbx_info,
        )

    for attempt in range(1, max_attempts + 1):
        code = extract_python_code(current_text)
        if code is None:
            history.append({"attempt": attempt, "is_retry": attempt > 1, "status": "no_python"})
            return _finish("no_python", "no_python_block")

        code_bytes = len(code.encode("utf-8"))
        if code_bytes > MAX_CODE_BYTES:
            history.append(
                {
                    "attempt": attempt,
                    "is_retry": attempt > 1,
                    "status": "rejected_size",
                    "bytes": code_bytes,
                }
            )
            if stream_print:
                print(
                    f"  [ARTEMIS] skipped ({code_bytes} B > limit {MAX_CODE_BYTES} B).",
                    flush=True,
                )
            return _finish("rejected_size", "size_limit")

        code_sha = _norm_code_sha(code)
        if code_sha in seen_code_hashes:
            if stream_print:
                print(
                    f"  [ARTEMIS] stopped at attempt {attempt}/{max_attempts} (repeated identical code).",
                    flush=True,
                )
            return _finish("failed", "repeated_code")
        seen_code_hashes.add(code_sha)

        analysis = analyze_python(code)
        all_warnings.extend(analysis.static_warnings)
        if analysis.ok:
            if initial_checks is None:
                initial_checks = analysis.check_count
            final_checks = analysis.check_count

        if not analysis.ok:
            err_msg = f"{analysis.syntax_error or 'SyntaxError'} (line {analysis.syntax_line})"
            if analysis.syntax_text:
                err_msg += f"\nLine: {analysis.syntax_text}"
            fp = _error_fingerprint(
                kind="syntax",
                exit_code=None,
                timed_out=False,
                stderr_tail="",
                stdout_tail="",
                syntax_error=err_msg,
            )
            history.append(
                {
                    "attempt": attempt,
                    "is_retry": attempt > 1,
                    "code_sha256": code_sha[:12],
                    "status": "syntax_error",
                    "error_summary": fp[3],
                }
            )
            if stream_print:
                print(
                    f"  [ARTEMIS] attempt {attempt}/{max_attempts} SYNTAX_ERROR ({fp[3]})",
                    flush=True,
                )
            if fp == prev_error_fp:
                return _finish("failed", "repeated_error")
            prev_error_fp = fp
            if attempt >= max_attempts:
                return _finish("failed", "max_retries")
            retry_prompt = _build_retry_prompt(
                attempt=attempt,
                max_attempts=max_attempts,
                backend_name=backend.name,
                status="syntax_error",
                exit_code=None,
                timed_out=False,
                log_name="n/a (AST check)",
                error_details=f"AST check failed before execution:\n{err_msg}",
                static_warnings=analysis.static_warnings,
                objective_en=objective_en,
                original_request=original_request,
                attachment_blocks=attachment_blocks,
                prev_code=code,
            )
            if stream_print:
                print(
                    f"  [ARTEMIS:RETRY {attempt}/{max_retries}] requesting corrected code...",
                    flush=True,
                )
            rresp = invoke_retry(retry_prompt, attempt + 1, max_attempts)
            did_retry = True
            total_retry_tokens += rresp.completion_tokens
            total_retry_elapsed_s += rresp.elapsed_s
            current_text = rresp.text
            current_obj = rresp.step_obj
            continue

        if not analysis.has_checks:
            history.append(
                {
                    "attempt": attempt,
                    "is_retry": attempt > 1,
                    "code_sha256": code_sha[:12],
                    "status": "no_tests",
                    "checks": 0,
                }
            )
            if stream_print:
                warn_note = (
                    f" | warnings={len(analysis.static_warnings)}"
                    if analysis.static_warnings
                    else ""
                )
                print(
                    f"  [ARTEMIS] skipped execution (no runnable tests/assertions found{warn_note}).",
                    flush=True,
                )
            return _finish("no_tests", "no_runnable_checks")

        exec_code, harness_added = _append_auto_harness(code, analysis)
        filename = f"artemis_check_{attempt:02d}.py"
        if stream_print:
            hnote = " +auto-runner" if harness_added else ""
            print(
                f"  [ARTEMIS] attempt {attempt}/{max_attempts} | running {filename} "
                f"({backend.name}, checks={analysis.check_count}{hnote})...",
                flush=True,
            )

        try:
            res = backend.run_python_code(
                workspace,
                exec_code,
                filename=filename,
                allow_workspace_imports=has_python_attachments,
            )
        except (RuntimeError, PermissionError, OSError, ValueError) as exc:
            err_str = f"{type(exc).__name__}: {exc}"
            history.append(
                {
                    "attempt": attempt,
                    "is_retry": attempt > 1,
                    "code_sha256": code_sha[:12],
                    "status": "sandbox_error",
                    "error_summary": err_str[:160],
                }
            )
            if stream_print:
                print(f"  [ARTEMIS] sandbox error ({err_str}).", flush=True)
            return _finish("sandbox_error", "sandbox_error")

        final_sbx_info = {
            "backend": res.backend,
            "workspace": str(workspace),
            "status": "timed_out" if res.timed_out else "executed",
            "exit_code": res.exit_code,
            "timed_out": res.timed_out,
            "truncated": res.truncated,
            "elapsed_s": res.elapsed_s,
            "log_path": str(res.log_path),
            "stdout_tail": res.stdout_tail,
            "stderr_tail": res.stderr_tail,
            "harness_added": harness_added,
        }

        if not res.timed_out and res.exit_code == 0:
            history.append(
                {
                    "attempt": attempt,
                    "is_retry": attempt > 1,
                    "code_sha256": code_sha[:12],
                    "status": "passed",
                    "exit_code": 0,
                    "timed_out": False,
                    "elapsed_s": res.elapsed_s,
                    "checks": analysis.check_count,
                    "log_path": str(res.log_path),
                }
            )
            if stream_print:
                wn = (
                    f" | warn={len(analysis.static_warnings)}"
                    if analysis.static_warnings
                    else ""
                )
                print(
                    f"  [ARTEMIS] attempt {attempt}/{max_attempts} PASS | "
                    f"exit=0 | {res.elapsed_s:.2f}s | checks={initial_checks}->{final_checks} | "
                    f"log={res.log_path.name}{wn}",
                    flush=True,
                )
                for w in analysis.static_warnings:
                    print(f"  [ARTEMIS WARN] {w}", flush=True)
            return _finish("passed", "ok")

        # Failed execution
        tb_loc = _extract_tb_location(
            res.stderr_tail,
            res.stdout_tail,
            target_filename=filename,
        )
        fp = _error_fingerprint(
            kind="exec",
            exit_code=res.exit_code,
            timed_out=res.timed_out,
            stderr_tail=res.stderr_tail,
            stdout_tail=res.stdout_tail,
            target_filename=filename,
        )
        if not res.timed_out and tb_loc is not None:
            exc_norm = _pick_exec_exc_line(res.stderr_tail, res.stdout_tail)
            err_summary = _format_tb_summary(exc_norm, tb_loc, include_lineno=True)
        else:
            err_summary = fp[3]
        history.append(
            {
                "attempt": attempt,
                "is_retry": attempt > 1,
                "code_sha256": code_sha[:12],
                "status": "timed_out" if res.timed_out else "failed",
                "exit_code": res.exit_code,
                "timed_out": res.timed_out,
                "elapsed_s": res.elapsed_s,
                "checks": analysis.check_count,
                "log_path": str(res.log_path),
                "error_summary": err_summary,
            }
        )
        if stream_print:
            label = "TIMEOUT" if res.timed_out else f"FAIL (exit={res.exit_code})"
            print(
                f"  [ARTEMIS] attempt {attempt}/{max_attempts} {label} | "
                f"{res.elapsed_s:.2f}s | log={res.log_path.name} | {err_summary}",
                flush=True,
            )

        missing_mod = _extract_missing_dep(res.stderr_tail)
        extra_hint = ""
        if missing_mod == "pytest":
            extra_hint = (
                "pytest is not installed in the isolated stdlib runner; rewrite tests "
                "using stdlib unittest or assert statements with no third-party imports."
            )
        elif (
            missing_mod is not None
            and missing_mod not in sys.stdlib_module_names
            and missing_mod not in staged_stems
        ):
            if stream_print:
                print(
                    f"  [ARTEMIS] stopped (missing non-stdlib dependency: '{missing_mod}').",
                    flush=True,
                )
            return _finish("skipped_missing_dep", f"missing_dep:{missing_mod}")

        if fp == prev_error_fp:
            if stream_print:
                print(
                    f"  [ARTEMIS] stopped at attempt {attempt}/{max_attempts} (repeated identical error).",
                    flush=True,
                )
            return _finish("failed", "repeated_error")
        prev_error_fp = fp

        if attempt >= max_attempts:
            return _finish("failed", "max_retries")

        err_parts = []
        if not res.timed_out and tb_loc is not None:
            tb_file, tb_lineno, tb_func, tb_src = tb_loc
            loc_lines = [f"Failing location: {Path(tb_file).name}:{tb_lineno} in {tb_func}"]
            if tb_src:
                loc_lines.append(f"Failing source line: {tb_src}")
            loc_lines.append(f"Error summary: {err_summary}")
            err_parts.append("\n".join(loc_lines))
        if res.stderr_tail.strip():
            err_parts.append(f"stderr:\n{_clip(res.stderr_tail, MAX_FEEDBACK_TAIL_CHARS)}")
        if res.stdout_tail.strip():
            err_parts.append(f"stdout:\n{_clip(res.stdout_tail, MAX_FEEDBACK_TAIL_CHARS)}")
        if not err_parts:
            err_parts.append("(no stdout/stderr captured)")

        retry_prompt = _build_retry_prompt(
            attempt=attempt,
            max_attempts=max_attempts,
            backend_name=res.backend,
            status="timed_out" if res.timed_out else "failed",
            exit_code=res.exit_code,
            timed_out=res.timed_out,
            log_name=res.log_path.name,
            error_details="\n\n".join(err_parts),
            static_warnings=analysis.static_warnings,
            objective_en=objective_en,
            original_request=original_request,
            attachment_blocks=attachment_blocks,
            prev_code=code,
            extra_hint=extra_hint,
        )
        if stream_print:
            print(
                f"  [ARTEMIS:RETRY {attempt}/{max_retries}] requesting corrected code...",
                flush=True,
            )
        rresp = invoke_retry(retry_prompt, attempt + 1, max_attempts)
        did_retry = True
        total_retry_tokens += rresp.completion_tokens
        total_retry_elapsed_s += rresp.elapsed_s
        current_text = rresp.text
        current_obj = rresp.step_obj

    return _finish("failed", "max_retries")