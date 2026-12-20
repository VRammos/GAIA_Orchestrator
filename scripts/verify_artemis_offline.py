from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

import artemis
import eleuthia
from llm_client import LMStudioClient
import orchestrator
import router
import sandbox

# A. Code extraction & AST checks
assert artemis.extract_python_code("No code here.") is None
assert artemis.extract_python_code('```json\n{"a": 1}\n```') is None
joined = artemis.extract_python_code(
    "```python\ndef add(a, b):\n    return a + b\n```\nTests:\n```python\nassert add(1, 2) == 3\n```"
)
assert joined is not None and "def add" in joined and "assert add(1, 2) == 3" in joined

an_warn = artemis.analyze_python("def parse_port(s):\n    assert s.isdigit()\n    return int(s)\n")
assert an_warn.ok and not an_warn.has_checks
assert any("parse_port" in w for w in an_warn.static_warnings)

an_syn = artemis.analyze_python("def broken(:\n    pass\n")
assert not an_syn.ok and an_syn.syntax_line == 1

an_uncalled = artemis.analyze_python("def test_one():\n    assert 1 == 1\n")
assert an_uncalled.has_checks and an_uncalled.uncalled_test_funcs == ("test_one",)

an_ut = artemis.analyze_python("import unittest\nclass T(unittest.TestCase):\n    def test_a(self): self.assertEqual(1, 1)\n")
assert an_ut.has_checks and an_ut.needs_unittest_runner

# CLI parsing & validation
assert orchestrator.parse_args([]).artemis_retries == 2
assert orchestrator.parse_args(["--artemis-retries", "0"]).artemis_retries == 0

# B. Full loop tests via SubprocessBackend
with TemporaryDirectory() as tmp:
    cfg = sandbox.SandboxConfig(workspace_root=Path(tmp) / "sbx")
    backend = sandbox.SubprocessBackend(cfg)

    # B1. Attempt 1 fails (parse_port(None) raises AssertionError) -> Attempt 2 passes
    prompts_seen = []

    def retry_fix(prompt: str, attempt: int, max_attempts: int) -> artemis.RetryResponse:
        prompts_seen.append(prompt)
        fixed = (
            "```python\n"
            "def parse_port(s):\n"
            "    if s is None:\n"
            "        return None\n"
            "    if not isinstance(s, str):\n"
            "        raise ValueError('bad type')\n"
            "    s = s.strip()\n"
            "    if not s.isascii() or not s.isdigit():\n"
            "        raise ValueError('bad port')\n"
            "    n = int(s)\n"
            "    return n if 1 <= n <= 65535 else None\n"
            "def test_ok():\n"
            "    assert parse_port(None) is None\n"
            "    assert parse_port('80') == 80\n"
            "```"
        )
        return artemis.RetryResponse(text=fixed, elapsed_s=0.1, completion_tokens=20)

    ws1 = sandbox.create_workspace(cfg, prefix="t1")
    buggy = (
        "```python\n"
        "def parse_port(s):\n"
        "    assert s is not None\n"
        "    return int(s)\n"
        "def test_ok():\n"
        "    assert parse_port(None) is None\n"
        "    assert parse_port('80') == 80\n"
        "```"
    )
    out1 = artemis.run_artemis_loop(
        backend=backend, workspace=ws1, initial_text=buggy, initial_step_obj=None,
        objective_en="Fix parse_port", original_request="Fix parse_port",
        attachment_blocks=[], has_python_attachments=False, staged_stems=set(),
        invoke_retry=retry_fix, max_retries=2, stream_print=False,
    )
    assert out1.artemis_info["status"] == "passed", out1.artemis_info
    assert out1.artemis_info["attempts"] == 2 and out1.artemis_info["retries_used"] == 1
    assert "AssertionError" in prompts_seen[0]

    # B2. Identical code stops early
    ws2 = sandbox.create_workspace(cfg, prefix="t2")
    same_fail = "```python\ndef test_bad():\n    assert 1 == 2\n```"
    out2 = artemis.run_artemis_loop(
        backend=backend, workspace=ws2, initial_text=same_fail, initial_step_obj=None,
        objective_en="x", original_request="x",
        attachment_blocks=[], has_python_attachments=False, staged_stems=set(),
        invoke_retry=lambda *a: artemis.RetryResponse(text=same_fail),
        max_retries=2, stream_print=False,
    )
    assert out2.artemis_info["status"] == "failed"
    assert out2.artemis_info["stop_reason"] == "repeated_code"

    # B3. Repeated identical error fingerprint stops early
    ws3 = sandbox.create_workspace(cfg, prefix="t3")
    calls3 = {"n": 0}
    def same_err_retry(*_a):
        calls3["n"] += 1
        return artemis.RetryResponse(text=f"```python\n# try {calls3['n']}\ndef test_bad():\n    assert 1 == 2\n```")
    out3 = artemis.run_artemis_loop(
        backend=backend, workspace=ws3, initial_text=same_fail, initial_step_obj=None,
        objective_en="x", original_request="x",
        attachment_blocks=[], has_python_attachments=False, staged_stems=set(),
        invoke_retry=same_err_retry, max_retries=2, stream_print=False,
    )
    assert out3.artemis_info["status"] == "failed"
    assert out3.artemis_info["stop_reason"] == "repeated_error"
    assert out3.artemis_info["attempts"] == 2

    # B4. Missing non-stdlib dependency stops immediately (no wasted retry)
    ws4 = sandbox.create_workspace(cfg, prefix="t4")
    dep_code = "```python\nimport totally_nonexistent_pkg_gaia_999\ndef test_x():\n    assert True\n```"
    out4 = artemis.run_artemis_loop(
        backend=backend, workspace=ws4, initial_text=dep_code, initial_step_obj=None,
        objective_en="x", original_request="x",
        attachment_blocks=[], has_python_attachments=False, staged_stems=set(),
        invoke_retry=lambda *a: (_ for _ in ()).throw(AssertionError("should not retry")),
        max_retries=2, stream_print=False,
    )
    assert out4.artemis_info["status"] == "skipped_missing_dep"

    # B5. Unexecuted library-only code -> no_tests (does not become verified)
    ws5 = sandbox.create_workspace(cfg, prefix="t5")
    lib_only = "```python\ndef mul(a, b):\n    return a * b\n```"
    out5 = artemis.run_artemis_loop(
        backend=backend, workspace=ws5, initial_text=lib_only, initial_step_obj=None,
        objective_en="x", original_request="x",
        attachment_blocks=[], has_python_attachments=False, staged_stems=set(),
        invoke_retry=lambda *a: (_ for _ in ()).throw(AssertionError("should not retry")),
        max_retries=2, stream_print=False,
    )
    assert out5.artemis_info["status"] == "no_tests"

# C. End-to-end orchestrator.execute_plan integration (MockTransport + Subprocess + ELEUTHIA)
llm_calls = {"n": 0}
def handler(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/api/v1/models/load":
        return httpx.Response(200, json={"instance_id": "inst-h", "load_time_seconds": 0.1})
    if request.url.path == "/v1/chat/completions":
        llm_calls["n"] += 1
        if llm_calls["n"] == 1:
            txt = (
                "```python\n"
                "def f(x):\n    return x\n"
                "def test_f():\n    assert f(1) == 2\n    assert f(2) == 2\n"
                "```"
            )
        else:
            txt = (
                "```python\n"
                "def f(x):\n    return 2\n"
                "def test_f():\n    assert f(2) == 2\n"
                "```"
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": txt}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 15},
            },
        )
    raise AssertionError(request.url.path)

with TemporaryDirectory() as tmp:
    db_path = Path(tmp) / "art.db"
    logs = Path(tmp) / "logs"
    sbx_cfg = sandbox.SandboxConfig(workspace_root=Path(tmp) / "sbx")
    with LMStudioClient(transport=httpx.MockTransport(handler)) as client, \
         eleuthia.EleuthiaStore(db_path) as store, \
         redirect_stdout(io.StringIO()):
        plan = router.RoutePlan(
            agent_sequence=["hephaestus"],
            objective_en="Implement f",
            original_request="@hephaestus Implement f",
            confidence="high",
            reason="explicit",
            mode="explicit",
        )
        steps = orchestrator.execute_plan(
            client, plan, [], raw_input=plan.original_request, logs_dir=logs,
            stream_print=False, use_streaming=False,
            sandbox_mode="subprocess", sandbox_config=sbx_cfg,
            rag_mode="fts", rag_store=store, artemis_retries=2,
        )
        assert len(steps) == 1 and llm_calls["n"] == 2
        ai = steps[0].artemis_info
        assert ai["status"] == "passed" and ai["check_count_decreased"] is True
        cached = store.get(steps[0].cache_info["key"])
        assert cached is not None and cached.trust == "verified"
        assert "[artemis: PASSED" in cached.content
        md = next(logs.glob("transcript_*.md")).read_text(encoding="utf-8")
        assert "*artemis: status=passed | attempts=2/3 | checks=3->2 | stop=ok*" in md

# D. Traceback location context, line-shift stability & distinct-check separation
tb_a1 = (
    "Traceback (most recent call last):\n"
    '  File "/workspace/artemis_check_01.py", line 41, in <module>\n'
    "    test_parse_port()\n"
    '  File "/workspace/artemis_check_01.py", line 28, in test_parse_port\n'
    '    assert parse_port("8080\\n") is None\n'
    "           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n"
    "AssertionError\n"
)
tb_a2 = (
    "Traceback (most recent call last):\n"
    '  File "/workspace/artemis_check_02.py", line 43, in <module>\n'
    "    test_parse_port()\n"
    '  File "/workspace/artemis_check_02.py", line 30, in test_parse_port\n'
    '    assert parse_port("8080\\n") is None\n'
    "           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n"
    "AssertionError\n"
)
fp_a1 = artemis._error_fingerprint(
    kind="exec", exit_code=1, timed_out=False, stderr_tail=tb_a1, stdout_tail="",
    target_filename="artemis_check_01.py",
)
fp_a2 = artemis._error_fingerprint(
    kind="exec", exit_code=1, timed_out=False, stderr_tail=tb_a2, stdout_tail="",
    target_filename="artemis_check_02.py",
)
assert fp_a1 == fp_a2, (fp_a1, fp_a2)
loc_a1 = artemis._extract_tb_location(tb_a1, target_filename="artemis_check_01.py")
loc_a2 = artemis._extract_tb_location(tb_a2, target_filename="artemis_check_02.py")
assert loc_a1 is not None and loc_a1[1] == 28 and loc_a1[2] == "test_parse_port"
assert loc_a2 is not None and loc_a2[1] == 30 and 'assert parse_port("8080\\n") is None' in loc_a2[3]
sum_a1 = artemis._format_tb_summary("AssertionError", loc_a1, include_lineno=True)
sum_a2 = artemis._format_tb_summary("AssertionError", loc_a2, include_lineno=True)
assert sum_a1 != sum_a2 and ":28 |" in sum_a1 and ":30 |" in sum_a2

tb_stdlib = (
    "Traceback (most recent call last):\n"
    '  File "/workspace/artemis_check_01.py", line 5, in test_regex\n'
    '    re.compile("[")\n'
    '  File "/usr/local/lib/python3.11/re/__init__.py", line 227, in compile\n'
    "    return _compile(pattern, flags)\n"
    "re.error: unterminated character set at position 0\n"
)
loc_re = artemis._extract_tb_location(tb_stdlib, target_filename="artemis_check_01.py")
assert loc_re is not None and loc_re[1] == 5 and loc_re[2] == "test_regex", loc_re
assert 're.compile("[")' in loc_re[3]

with TemporaryDirectory() as tmp:
    cfg_d = sandbox.SandboxConfig(workspace_root=Path(tmp) / "sbx")
    backend_d = sandbox.SubprocessBackend(cfg_d)
    ws_d = sandbox.create_workspace(cfg_d, prefix="td")
    prompts_d = []
    attempt1_d = (
        "```python\n"
        "def fn(s):\n    return s\n"
        "def test_fn():\n"
        "    assert fn('a') == 'A'\n"
        "    assert fn('b') == 'B'\n"
        "```"
    )
    responses_d = [
        "```python\n"
        "def fn(s):\n    return 'A' if s == 'a' else s\n"
        "def test_fn():\n"
        "    assert fn('a') == 'A'\n"
        "    assert fn('b') == 'B'\n"
        "```",
        "```python\n"
        "def fn(s):\n    return s.upper()\n"
        "def test_fn():\n"
        "    assert fn('a') == 'A'\n"
        "    assert fn('b') == 'B'\n"
        "```",
    ]
    def retry_d(prompt: str, attempt: int, max_attempts: int) -> artemis.RetryResponse:
        prompts_d.append(prompt)
        return artemis.RetryResponse(text=responses_d[len(prompts_d) - 1])
    out_d = artemis.run_artemis_loop(
        backend=backend_d, workspace=ws_d, initial_text=attempt1_d, initial_step_obj=None,
        objective_en="Upper", original_request="Upper",
        attachment_blocks=[], has_python_attachments=False, staged_stems=set(),
        invoke_retry=retry_d, max_retries=2, stream_print=False,
    )
    assert out_d.artemis_info["status"] == "passed", out_d.artemis_info
    assert out_d.artemis_info["attempts"] == 3 and out_d.artemis_info["retries_used"] == 2
    h_d = out_d.artemis_info["history"]
    assert "test_fn:4" in h_d[0]["error_summary"] and "assert fn('a') == 'A'" in h_d[0]["error_summary"], h_d[0]
    assert "test_fn:5" in h_d[1]["error_summary"] and "assert fn('b') == 'B'" in h_d[1]["error_summary"], h_d[1]
    assert "Failing location: artemis_check_01.py:4 in test_fn" in prompts_d[0]
    assert "Failing location: artemis_check_02.py:5 in test_fn" in prompts_d[1]
    assert "Failing source line: assert fn('b') == 'B'" in prompts_d[1]

print("ARTEMIS_OFFLINE_OK")