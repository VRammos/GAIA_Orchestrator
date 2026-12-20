from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any, Literal
from urllib.parse import urlsplit
import uuid

import sandbox
import web_checks
import web_sandbox as ws

DomainName = Literal["web_api", "app_code", "arch_iac", "net_iot", "custom_script"]
RunnerName = Literal["web_check", "static_inspect", "custom_python", "manual_task"]
RiskLevel = Literal["low", "medium", "high"]

DOMAINS: tuple[DomainName, ...] = ("web_api", "app_code", "arch_iac", "net_iot", "custom_script")
RUNNERS: tuple[RunnerName, ...] = ("web_check", "static_inspect", "custom_python", "manual_task")
MAX_PROPOSALS = 8
MAX_SCRIPT_BYTES = 40_000
MAX_STATIC_FILES = 200
MAX_STATIC_BYTES = 20_000_000

DEFAULT_ALLOWED_TARGET_ROOTS: tuple[Path, ...] = (
    Path(r"D:\GAIA_Arena\targets"),
    Path(r"D:\GAIA_Arena\engagements"),
    Path(r"D:\GAIA_Arena\runs"),
)

_RISKY_IMPORTS = frozenset((
    "subprocess", "ctypes", "socket", "httpx", "requests", "urllib",
    "http", "ftplib", "paramiko", "shutil", "tempfile", "multiprocessing",
    "threading", "smtplib", "telnetlib", "ssl", "asyncio",
))
_NET_IMPORTS = frozenset((
    "socket", "httpx", "requests", "urllib", "http", "ftplib",
    "paramiko", "smtplib", "telnetlib", "ssl",
))
_RISKY_CALLS = frozenset(("eval", "exec", "compile", "__import__", "system", "popen", "rmtree"))
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_RISK_ORDER = {"low": 0, "medium": 1, "high": 2}


@dataclass(frozen=True)
class ActionProposal:
    proposal_id: str
    domain: DomainName
    runner: RunnerName
    title: str
    rationale: str
    expected_signal: str
    claimed_risk: str
    computed_risk: RiskLevel
    requires_network: bool
    requires_confirm: bool
    requires_typed_host: bool
    expected_host: str | None
    target_path: str | None
    warnings: tuple[str, ...]
    payload: dict[str, Any]
    digest_sha256: str
    created_utc: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["warnings"] = list(self.warnings)
        return d


@dataclass(frozen=True)
class ActionExecutionResult:
    proposal_id: str
    runner: RunnerName
    domain: DomainName
    run_id: str
    workspace: Path
    exit_code: int | None
    timed_out: bool
    elapsed_s: float
    stdout_tail: str
    stderr_tail: str
    report_path: Path | None
    report: dict[str, Any] | None


def _max_risk(a: RiskLevel, b: RiskLevel) -> RiskLevel:
    return a if _RISK_ORDER[a] >= _RISK_ORDER[b] else b


def compute_digest(core: dict[str, Any]) -> str:
    canonical = json.dumps(core, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _proposal_core(
    *,
    domain: str,
    runner: str,
    title: str,
    rationale: str,
    expected_signal: str,
    target_path: str | None,
    expected_host: str | None,
    requires_network: bool,
    payload: dict[str, Any],
) -> dict[str, Any]:
    return {
        "domain": domain,
        "runner": runner,
        "title": title,
        "rationale": rationale,
        "expected_signal": expected_signal,
        "target_path": target_path,
        "expected_host": expected_host,
        "requires_network": requires_network,
        "payload": payload,
    }


def resolve_arena_target(
    raw_path: str,
    *,
    allowed_roots: tuple[Path, ...] = DEFAULT_ALLOWED_TARGET_ROOTS,
) -> Path:
    if not raw_path or not isinstance(raw_path, str):
        raise ValueError("target_path must be a non-empty string.")
    if "\x00" in raw_path:
        raise ValueError("target_path contains null byte.")
    p = Path(raw_path.strip())
    if not p.is_absolute():
        raise ValueError(f"target_path must be an absolute path inside D:\\GAIA_Arena: {raw_path!r}")
    resolved = p.resolve()
    ok = False
    for root in allowed_roots:
        r_root = root.resolve()
        if resolved == r_root or resolved.is_relative_to(r_root):
            ok = True
            break
    if not ok:
        roots_txt = ", ".join(str(r) for r in allowed_roots)
        raise ValueError(f"target_path escapes allowed arena roots ({roots_txt}): {resolved}")
    if not resolved.exists():
        raise ValueError(f"target_path does not exist: {resolved}")
    return resolved


def inspect_python_script(script: str) -> tuple[list[str], bool]:
    if not isinstance(script, str) or not script.strip():
        raise ValueError("python_script must be a non-empty string.")
    if len(script.encode("utf-8")) > MAX_SCRIPT_BYTES:
        raise ValueError(f"python_script exceeds {MAX_SCRIPT_BYTES} bytes.")
    try:
        tree = ast.parse(script)
    except SyntaxError as exc:
        raise ValueError(f"python_script has SyntaxError at line {exc.lineno}: {exc.msg}") from exc

    warnings: list[str] = []
    uses_net_lib = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in _RISKY_IMPORTS:
                    warnings.append(f"import {alias.name}")
                if root in _NET_IMPORTS:
                    uses_net_lib = True
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".", 1)[0]
            if root in _RISKY_IMPORTS:
                warnings.append(f"from {node.module} import ...")
            if root in _NET_IMPORTS:
                uses_net_lib = True
        elif isinstance(node, ast.Call):
            fn_name = ""
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                fn_name = node.func.attr
            if fn_name in _RISKY_CALLS:
                warnings.append(f"call {fn_name}()")
            elif fn_name == "open" and len(node.args) >= 2:
                mode_arg = node.args[1]
                if isinstance(mode_arg, ast.Constant) and isinstance(mode_arg.value, str):
                    if any(ch in mode_arg.value for ch in ("w", "a", "x", "+")):
                        warnings.append(f"open(..., mode={mode_arg.value!r})")
    dedup = sorted(set(warnings))
    return dedup, uses_net_lib


def evaluate_proposal(
    raw: dict[str, Any],
    *,
    allowed_roots: tuple[Path, ...] = DEFAULT_ALLOWED_TARGET_ROOTS,
) -> ActionProposal:
    if not isinstance(raw, dict):
        raise ValueError("Proposal must be a JSON object.")

    domain = str(raw.get("domain") or "web_api").strip().lower()
    if domain not in DOMAINS:
        raise ValueError(f"Unsupported domain {domain!r}; expected one of {DOMAINS}.")

    runner = str(raw.get("runner") or "").strip().lower()
    if runner not in RUNNERS:
        raise ValueError(f"Unsupported runner {runner!r}; expected one of {RUNNERS}.")

    title = str(raw.get("title") or "").strip()[:140]
    if not title:
        raise ValueError("Proposal title must be non-empty.")
    rationale = str(raw.get("rationale") or "").strip()[:800]
    expected_signal = str(raw.get("expected_signal") or "").strip()[:400]
    claimed_risk = str(raw.get("claimed_risk") or "unknown").strip().lower()
    raw_payload = raw.get("payload") if isinstance(raw.get("payload"), dict) else {}

    warnings: list[str] = []
    computed_risk: RiskLevel = "low"
    requires_network = False
    requires_confirm = True
    requires_typed_host = False
    expected_host: str | None = None
    target_path: str | None = None
    clean_payload: dict[str, Any] = {}

    if runner == "manual_task":
        computed_risk = "low"
        requires_network = False
        requires_confirm = False
        steps = [str(s).strip()[:300] for s in (raw_payload.get("steps") or []) if str(s).strip()][:12]
        clean_payload = {"steps": steps}

    elif runner == "web_check":
        seed_url = str(raw_payload.get("seed_url") or "").strip()
        profile = str(raw_payload.get("profile") or "recon").strip().lower()
        if profile not in web_checks.PROFILES:
            raise ValueError(f"Invalid web_check profile: {profile!r}")
        sp = urlsplit(seed_url)
        if sp.scheme.lower() not in ("http", "https") or not sp.hostname:
            raise ValueError(f"web_check seed_url must be http(s)://host...: {seed_url!r}")
        expected_host = sp.hostname.lower().rstrip(".")
        port = sp.port if sp.port is not None else (443 if sp.scheme.lower() == "https" else 80)
        extra_hosts = [str(h).strip().lower().rstrip(".") for h in (raw_payload.get("extra_hosts") or []) if str(h).strip()]
        extra_ports = [int(p) for p in (raw_payload.get("extra_ports") or []) if 1 <= int(p) <= 65535]
        targeted_checks = [str(c).strip().lower() for c in (raw_payload.get("targeted_checks") or []) if str(c).strip()]
        if profile == "targeted":
            bad_t = [c for c in targeted_checks if c not in web_checks.TARGETED_CHECKS]
            if bad_t:
                raise ValueError(f"Unknown targeted check(s): {bad_t}")
            if not targeted_checks:
                raise ValueError("targeted web_check requires at least one targeted_checks item.")
        allow_private = bool(raw_payload.get("allow_private_ips", False))
        p_meta = web_checks.PROFILE_META[profile]
        max_req = int(raw_payload.get("max_requests") or p_meta["default_max_requests"])
        delay = float(raw_payload["min_delay_s"]) if raw_payload.get("min_delay_s") is not None else float(p_meta["default_min_delay_s"])
        probe_url = str(raw_payload.get("probe_url") or "").strip() or None
        wordlist_name = str(raw_payload.get("wordlist_name") or "").strip() or None

        # Validate ScopePolicy bounds early without requiring live confirm yet
        hosts = tuple(dict.fromkeys([expected_host, *extra_hosts]))
        ports = tuple(dict.fromkeys([port, *extra_ports]))
        pol = ws.ScopePolicy(
            allowed_hosts=hosts,
            allowed_ports=ports,
            allow_private_ips=allow_private,
            max_requests=max_req,
            min_delay_s=delay,
        )
        ws.validate_url(seed_url, pol, resolve_dns=False)
        if probe_url:
            ws.validate_url(probe_url, pol, resolve_dns=False)
        if wordlist_name:
            web_checks.resolve_wordlist(wordlist_name)

        offline_only = (profile == "targeted" and targeted_checks == ["jwt_inspect"])
        requires_network = not offline_only
        computed_risk = "low" if (offline_only or profile == "recon") else ("medium" if profile == "light_attack" else "high")
        requires_typed_host = bool(p_meta["needs_typed_host"]) and not offline_only
        if allow_private:
            warnings.append("allow_private_ips=True requested (isolated lab targets only)")
            computed_risk = _max_risk(computed_risk, "high")
        if extra_hosts:
            warnings.append(f"extra_hosts={extra_hosts}")

        clean_payload = {
            "seed_url": seed_url,
            "profile": profile,
            "extra_hosts": extra_hosts,
            "extra_ports": extra_ports,
            "allow_private_ips": allow_private,
            "max_requests": max_req,
            "min_delay_s": delay,
            "targeted_checks": targeted_checks,
            "probe_url": probe_url,
            "wordlist_name": wordlist_name,
        }

    elif runner == "static_inspect":
        raw_tpath = str(raw_payload.get("target_path") or raw.get("target_path") or "").strip()
        resolved = resolve_arena_target(raw_tpath, allowed_roots=allowed_roots)
        target_path = str(resolved)
        checks = [
            str(c).strip().lower()
            for c in (raw_payload.get("checks") or ["inventory", "secrets_scan", "iac_lint", "apk_inventory"])
            if str(c).strip()
        ]
        valid_checks = {"inventory", "secrets_scan", "iac_lint", "apk_inventory", "json_yaml_summary"}
        bad_c = [c for c in checks if c not in valid_checks]
        if bad_c:
            raise ValueError(f"Unknown static_inspect check(s): {bad_c}")
        requires_network = False
        computed_risk = "low"
        requires_confirm = True
        requires_typed_host = False
        clean_payload = {"target_path": target_path, "checks": sorted(set(checks))}

    elif runner == "custom_python":
        script = str(raw_payload.get("python_script") or "")
        ast_warnings, uses_net_lib = inspect_python_script(script)
        net_mode = str(raw_payload.get("network") or "none").strip().lower()
        if net_mode not in ("none", "bridge"):
            raise ValueError(f"custom_python network must be 'none' or 'bridge', got {net_mode!r}")
        raw_tpath = str(raw_payload.get("target_path") or "").strip()
        if raw_tpath:
            target_path = str(resolve_arena_target(raw_tpath, allowed_roots=allowed_roots))
        allowed_hosts: list[str] = []
        allow_private = bool(raw_payload.get("allow_private_ips", False))
        if net_mode == "bridge":
            raw_hosts = raw_payload.get("allowed_hosts") or []
            if not raw_hosts:
                raise ValueError("custom_python with network='bridge' requires explicit allowed_hosts.")
            pol = ws.ScopePolicy(allowed_hosts=tuple(raw_hosts), allow_private_ips=allow_private)
            allowed_hosts = list(pol.allowed_hosts)
            expected_host = allowed_hosts[0]
            requires_network = True
            requires_typed_host = True
            computed_risk = "high"
            warnings.append(f"outbound network enabled (bridge) for {allowed_hosts}")
        else:
            requires_network = False
            computed_risk = "medium" if ast_warnings else "low"
            if uses_net_lib:
                warnings.append("imports networking module while network='none' (will fail to connect)")
        if ast_warnings:
            warnings.extend(ast_warnings)
            if any(w.startswith(("import subprocess", "from subprocess", "call system(", "call eval(", "call exec(", "call popen(", "call rmtree(")) for w in ast_warnings):
                computed_risk = _max_risk(computed_risk, "high")
        if raw_payload.get("timeout_s") is not None:
            t_s = float(raw_payload["timeout_s"])
            if not (1.0 <= t_s <= 180.0):
                raise ValueError("custom_python timeout_s must be between 1 and 180.")
        else:
            t_s = 60.0
        clean_payload = {
            "python_script": script,
            "network": net_mode,
            "allowed_hosts": allowed_hosts,
            "allow_private_ips": allow_private,
            "target_path": target_path,
            "timeout_s": t_s,
        }

    if claimed_risk in _RISK_ORDER and _RISK_ORDER[claimed_risk] < _RISK_ORDER[computed_risk]:
        warnings.append(f"LLM claimed risk={claimed_risk!r}, upgraded to {computed_risk!r} by policy")

    core = _proposal_core(
        domain=domain,
        runner=runner,
        title=title,
        rationale=rationale,
        expected_signal=expected_signal,
        target_path=target_path,
        expected_host=expected_host,
        requires_network=requires_network,
        payload=clean_payload,
    )
    digest = compute_digest(core)
    return ActionProposal(
        proposal_id=f"act_{uuid.uuid4().hex[:10]}",
        domain=domain,  # type: ignore[arg-type]
        runner=runner,  # type: ignore[arg-type]
        title=title,
        rationale=rationale,
        expected_signal=expected_signal,
        claimed_risk=claimed_risk,
        computed_risk=computed_risk,
        requires_network=requires_network,
        requires_confirm=requires_confirm,
        requires_typed_host=requires_typed_host,
        expected_host=expected_host,
        target_path=target_path,
        warnings=tuple(warnings),
        payload=clean_payload,
        digest_sha256=digest,
        created_utc=datetime.now(timezone.utc).isoformat(),
    )


def parse_proposals_from_text(
    raw_text: str,
    *,
    allowed_roots: tuple[Path, ...] = DEFAULT_ALLOWED_TARGET_ROOTS,
) -> tuple[str, list[ActionProposal], list[str]]:
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty HADES proposal response.")
    m = _FENCE_RE.search(text)
    blob = m.group(1) if m else text
    if not m:
        s_idx = blob.find("{")
        e_idx = blob.rfind("}")
        if s_idx == -1 or e_idx <= s_idx:
            raise ValueError("Could not locate JSON object in HADES response.")
        blob = blob[s_idx : e_idx + 1]
    data = json.loads(blob)
    if not isinstance(data, dict):
        raise ValueError("Top-level HADES proposal payload must be a JSON object.")
    summary = str(data.get("summary") or "").strip()[:1200]
    raw_items = data.get("proposals")
    if not isinstance(raw_items, list):
        raise ValueError("Missing 'proposals' list in HADES JSON output.")
    accepted: list[ActionProposal] = []
    rejected: list[str] = []
    for idx, item in enumerate(raw_items[:MAX_PROPOSALS], start=1):
        try:
            accepted.append(evaluate_proposal(item, allowed_roots=allowed_roots))
        except (ValueError, TypeError) as exc:
            rejected.append(f"proposal[{idx}]: {exc}")
    return summary, accepted, rejected


_STATIC_INSPECT_SCRIPT = r'''
import json
from pathlib import Path
import re
import zipfile

CFG = json.loads(Path("/workspace/_static_job.json").read_text(encoding="utf-8"))
CHECKS = set(CFG["checks"])
MAX_FILES = int(CFG["max_files"])
MAX_BYTES = int(CFG["max_bytes"])
TARGET = Path("/target")

SECRET_RES = (
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("github_pat", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,48}\b")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
)
IAC_RULES = (
    ("privileged_container", "high", re.compile(r"privileged\s*:\s*true", re.IGNORECASE)),
    ("docker_sock_mount", "high", re.compile(r"/var/run/docker\.sock", re.IGNORECASE)),
    ("host_network", "medium", re.compile(r"network_mode\s*:\s*['\"]?host['\"]?", re.IGNORECASE)),
    ("dockerfile_root_user", "medium", re.compile(r"^\s*USER\s+(?:root|0(?::0)?)\s*$", re.IGNORECASE | re.MULTILINE)),
    ("latest_image_tag", "low", re.compile(r"^\s*FROM\s+\S+:latest\b", re.IGNORECASE | re.MULTILINE)),
    ("bind_all_interfaces", "low", re.compile(r"\b0\.0\.0\.0\b")),
)

files = []
if TARGET.is_file():
    files = [TARGET]
elif TARGET.is_dir():
    for p in sorted(TARGET.rglob("*")):
        if p.is_file():
            files.append(p)
            if len(files) >= MAX_FILES:
                break

findings = []
inventory = []
apk_reports = []
total_bytes = 0

for fp in files:
    rel = str(fp.relative_to(TARGET)) if TARGET.is_dir() else fp.name
    try:
        sz = fp.stat().st_size
    except OSError:
        continue
    if "inventory" in CHECKS:
        inventory.append({"path": rel, "bytes": sz, "ext": fp.suffix.lower()})
    if total_bytes >= MAX_BYTES:
        continue
    low_name = fp.name.lower()
    if "apk_inventory" in CHECKS and fp.suffix.lower() in (".apk", ".jar", ".war", ".zip") and sz <= 20_000_000:
        try:
            with zipfile.ZipFile(fp, "r") as zf:
                names = zf.namelist()
                has_manifest = "AndroidManifest.xml" in names
                dex_files = [n for n in names if n.endswith(".dex")]
                so_files = [n for n in names if n.endswith(".so")][:40]
                apk_reports.append({
                    "file": rel,
                    "entries": len(names),
                    "has_android_manifest": has_manifest,
                    "dex_count": len(dex_files),
                    "native_libs_sample": so_files,
                })
        except zipfile.BadZipFile:
            findings.append({"severity": "info", "check": "apk_inventory", "title": "Invalid zip/archive", "file": rel, "evidence": ""})
        continue
    if sz > 1_000_000:
        continue
    if fp.suffix.lower() in (".png", ".jpg", ".jpeg", ".gif", ".bin", ".exe", ".dll", ".so", ".pdf", ".pcap", ".pcapng"):
        continue
    try:
        raw = fp.read_bytes()
    except OSError:
        continue
    total_bytes += len(raw)
    if b"\x00" in raw[:4096]:
        continue
    txt = raw.decode("utf-8", errors="replace")

    if "secrets_scan" in CHECKS:
        for rule_id, rx in SECRET_RES:
            for m in rx.finditer(txt):
                val = m.group(0)
                findings.append({
                    "severity": "high",
                    "check": f"secret:{rule_id}",
                    "title": f"Possible {rule_id} detected",
                    "file": rel,
                    "evidence": val[:6] + "...[REDACTED]",
                })
                if len(findings) >= 120:
                    break

    if "iac_lint" in CHECKS and (
        "dockerfile" in low_name
        or fp.suffix.lower() in (".yml", ".yaml", ".tf", ".hcl", ".conf", ".ini", ".env")
    ):
        for rule_id, sev, rx in IAC_RULES:
            if rx.search(txt):
                findings.append({
                    "severity": sev,
                    "check": f"iac:{rule_id}",
                    "title": f"Config/IaC smell: {rule_id}",
                    "file": rel,
                    "evidence": rule_id,
                })

out = {
    "target_file_count": len(files),
    "bytes_scanned": total_bytes,
    "inventory": inventory[:80],
    "archives": apk_reports,
    "findings": findings[:120],
}
Path("/workspace/report.json").write_text(json.dumps(out, ensure_ascii=True, indent=2), encoding="utf-8", newline="\n")
print(f"STATIC_INSPECT_DONE files={len(files)} findings={len(out['findings'])} archives={len(apk_reports)}")
'''


def _run_docker_with_extra_mount(
    workspace: Path,
    command: list[str],
    policy: ws.ScopePolicy,
    *,
    network: str,
    ro_target: Path | None = None,
    mount_as_file: bool = False,
) -> ws.WebSandboxResult:
    docker_bin = shutil.which("docker")
    if not docker_bin:
        raise RuntimeError("docker binary not found on PATH.")
    cname = f"gaia-hades-act-{uuid.uuid4().hex[:10]}"
    argv = ws.build_web_docker_argv(
        workspace,
        command,
        policy,
        container_name=cname,
        docker_bin=docker_bin,
        network=network,
    )
    if ro_target is not None:
        dest = f"/target/{ro_target.name}" if mount_as_file else "/target"
        insert_at = len(argv) - len(command) - 1
        argv[insert_at:insert_at] = ["-v", f"{ro_target.resolve()}:{dest}:ro"]

    log_path = workspace / "run.log"
    t0 = time.perf_counter()
    timed_out = False
    exit_code: int | None = None
    stdout_str = ""
    stderr_str = ""
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=policy.container_timeout_s,
            check=False,
        )
        exit_code = proc.returncode
        stdout_str = proc.stdout or ""
        stderr_str = proc.stderr or ""
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        raw_out = exc.stdout or b""
        raw_err = exc.stderr or b""
        stdout_str = raw_out.decode("utf-8", errors="replace") if isinstance(raw_out, bytes) else str(raw_out)
        stderr_str = raw_err.decode("utf-8", errors="replace") if isinstance(raw_err, bytes) else str(raw_err)
        subprocess.run(
            [docker_bin, "rm", "-f", cname],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )

    elapsed = round(time.perf_counter() - t0, 3)
    combined = (
        f"CMD: {' '.join(argv)}\n"
        f"EXIT: {exit_code} | TIMED_OUT: {timed_out} | ELAPSED_S: {elapsed}\n"
        f"--- STDOUT ---\n{stdout_str}\n"
        f"--- STDERR ---\n{stderr_str}\n"
    )
    log_path.write_text(combined[: ws.DEFAULT_MAX_LOG_BYTES], encoding="utf-8", newline="\n")
    return ws.WebSandboxResult(
        container_name=cname,
        workspace=workspace,
        log_path=log_path,
        exit_code=exit_code,
        timed_out=timed_out,
        elapsed_s=elapsed,
        stdout_tail=stdout_str[-4000:],
        stderr_tail=stderr_str[-4000:],
        command=argv,
    )


def execute_approved_proposal(
    proposal: ActionProposal,
    *,
    approval_digest: str,
    confirm_scope: bool = False,
    typed_host_confirm: str = "",
    raw_jwt: str | None = None,
    auth_header_a: str | None = None,
    auth_header_b: str | None = None,
    workspaces_root: Path | None = None,
    allowed_roots: tuple[Path, ...] = DEFAULT_ALLOWED_TARGET_ROOTS,
) -> ActionExecutionResult:
    if not approval_digest or not hmac.compare_digest(approval_digest.strip().lower(), proposal.digest_sha256):
        raise ValueError("Approval digest mismatch; proposal content changed or approval invalid.")
    if proposal.runner == "manual_task":
        raise ValueError("manual_task proposals are checklist items and cannot be executed in Docker.")
    if proposal.requires_confirm and not confirm_scope:
        raise ValueError("Explicit human confirmation (confirm_scope=True) is required before execution.")
    if proposal.requires_typed_host:
        typed = (typed_host_confirm or "").strip().lower().rstrip(".")
        if not proposal.expected_host or typed != proposal.expected_host:
            raise ValueError(f"typed_host_confirm must match {proposal.expected_host!r}.")

    ws_root = workspaces_root or (
        ws.DEFAULT_WEB_WORKSPACES_ROOT if ws.DEFAULT_WEB_WORKSPACES_ROOT.is_dir() else sandbox.DEFAULT_WORKSPACES_ROOT
    )
    p = proposal.payload

    if proposal.runner == "web_check":
        req = web_checks.CheckRequest(
            seed_url=p["seed_url"],
            profile=p["profile"],
            extra_hosts=tuple(p.get("extra_hosts") or ()),
            extra_ports=tuple(p.get("extra_ports") or ()),
            allow_private_ips=bool(p.get("allow_private_ips", False)),
            max_requests=p.get("max_requests"),
            min_delay_s=p.get("min_delay_s"),
            targeted_checks=tuple(p.get("targeted_checks") or ()),
            wordlist_name=p.get("wordlist_name"),
            probe_url=p.get("probe_url"),
            raw_jwt=raw_jwt,
            auth_header_a=auth_header_a,
            auth_header_b=auth_header_b,
            confirm_scope=confirm_scope,
            typed_host_confirm=typed_host_confirm,
        )
        res = web_checks.run_profile(req, workspaces_root=ws_root)
        sandbox.stage_file(res.workspace, "approval.json", json.dumps({
            "proposal": proposal.to_dict(),
            "approved_utc": datetime.now(timezone.utc).isoformat(),
            "approval_digest": approval_digest,
        }, ensure_ascii=True, indent=2))
        return ActionExecutionResult(
            proposal_id=proposal.proposal_id,
            runner=proposal.runner,
            domain=proposal.domain,
            run_id=res.workspace.name,
            workspace=res.workspace,
            exit_code=res.exit_code,
            timed_out=res.timed_out,
            elapsed_s=res.elapsed_s,
            stdout_tail=res.stdout_tail,
            stderr_tail=res.stderr_tail,
            report_path=res.report_path,
            report=res.report,
        )

    sbx_cfg = sandbox.SandboxConfig(workspace_root=ws_root)
    run_dir = sandbox.create_workspace(sbx_cfg, prefix="hades_web")
    sandbox.stage_file(run_dir, "approval.json", json.dumps({
        "proposal": proposal.to_dict(),
        "approved_utc": datetime.now(timezone.utc).isoformat(),
        "approval_digest": approval_digest,
    }, ensure_ascii=True, indent=2))

    if proposal.runner == "static_inspect":
        target = resolve_arena_target(p["target_path"], allowed_roots=allowed_roots)
        sandbox.stage_file(run_dir, "_static_job.json", json.dumps({
            "checks": list(p["checks"]),
            "max_files": MAX_STATIC_FILES,
            "max_bytes": MAX_STATIC_BYTES,
        }, ensure_ascii=True))
        sandbox.stage_file(run_dir, "_gaia_static_inspect.py", _STATIC_INSPECT_SCRIPT)
        pol = ws.ScopePolicy(allowed_hosts=("offline.invalid",), container_timeout_s=90.0)
        res = _run_docker_with_extra_mount(
            run_dir,
            ["python3", "/workspace/_gaia_static_inspect.py"],
            pol,
            network="none",
            ro_target=target,
            mount_as_file=False,
        )
        rep_p = run_dir / "report.json"
        rep_data = json.loads(rep_p.read_text(encoding="utf-8", errors="replace")) if rep_p.is_file() else None
        sandbox.stage_file(run_dir, "scope.json", json.dumps({
            "profile": f"static:{proposal.domain}",
            "seed_url": str(target),
            "runner": "static_inspect",
        }, ensure_ascii=True, indent=2))
        if isinstance(rep_data, dict):
            rep_data.setdefault("profile", f"static:{proposal.domain}")
            rep_data.setdefault("seed_url", str(target))
            rep_data.setdefault("requests_sent", 0)
            rep_p.write_text(json.dumps(rep_data, ensure_ascii=True, indent=2), encoding="utf-8", newline="\n")
        return ActionExecutionResult(
            proposal_id=proposal.proposal_id,
            runner=proposal.runner,
            domain=proposal.domain,
            run_id=run_dir.name,
            workspace=run_dir,
            exit_code=res.exit_code,
            timed_out=res.timed_out,
            elapsed_s=res.elapsed_s,
            stdout_tail=res.stdout_tail,
            stderr_tail=res.stderr_tail,
            report_path=rep_p if rep_p.is_file() else None,
            report=rep_data,
        )

    # custom_python
    net_mode = p["network"]
    hosts = tuple(p["allowed_hosts"]) if net_mode == "bridge" else ("offline.invalid",)
    pol = ws.ScopePolicy(
        allowed_hosts=hosts,
        allow_private_ips=bool(p.get("allow_private_ips", False)),
        container_timeout_s=float(p.get("timeout_s") or 60.0),
    )
    ro_target = resolve_arena_target(p["target_path"], allowed_roots=allowed_roots) if p.get("target_path") else None
    sandbox.stage_file(run_dir, "hades_task.py", p["python_script"])
    res = _run_docker_with_extra_mount(
        run_dir,
        ["python3", "/workspace/hades_task.py"],
        pol,
        network=net_mode,
        ro_target=ro_target,
        mount_as_file=(ro_target is not None and ro_target.is_file()),
    )
    rep_p = run_dir / "report.json"
    rep_data = json.loads(rep_p.read_text(encoding="utf-8", errors="replace")) if rep_p.is_file() else None
    if rep_data is None:
        rep_data = {
            "profile": f"custom:{proposal.domain}",
            "seed_url": proposal.expected_host or (str(ro_target) if ro_target else "offline"),
            "requests_sent": 0,
            "stdout_tail": res.stdout_tail,
            "stderr_tail": res.stderr_tail,
            "exit_code": res.exit_code,
            "findings": [],
        }
        rep_p.write_text(json.dumps(rep_data, ensure_ascii=True, indent=2), encoding="utf-8", newline="\n")
    sandbox.stage_file(run_dir, "scope.json", json.dumps({
        "profile": f"custom:{proposal.domain}",
        "seed_url": rep_data.get("seed_url", "offline"),
        "runner": "custom_python",
    }, ensure_ascii=True, indent=2))
    return ActionExecutionResult(
        proposal_id=proposal.proposal_id,
        runner=proposal.runner,
        domain=proposal.domain,
        run_id=run_dir.name,
        workspace=run_dir,
        exit_code=res.exit_code,
        timed_out=res.timed_out,
        elapsed_s=res.elapsed_s,
        stdout_tail=res.stdout_tail,
        stderr_tail=res.stderr_tail,
        report_path=rep_p,
        report=rep_data,
    )
