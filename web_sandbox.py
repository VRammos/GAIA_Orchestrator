from __future__ import annotations

from dataclasses import asdict, dataclass
import ipaddress
import json
from pathlib import Path
import re
import shutil
import socket
import subprocess
import time
from typing import Any
from urllib.parse import urlsplit
import uuid

import sandbox

DEFAULT_WEB_IMAGE = "gaia-hades-web:v1"
DEFAULT_WEB_WORKSPACES_ROOT = Path(r"D:\GAIA_Arena\runs")
DEFAULT_WEB_MEMORY = "768m"
DEFAULT_WEB_CPUS = "1.5"
DEFAULT_WEB_PIDS = 192
DEFAULT_WEB_USER = "10001:10001"
DEFAULT_TMPFS_SPEC = "/tmp:rw,noexec,nosuid,size=64m,mode=1777"
DEFAULT_MAX_LOG_BYTES = 2_000_000

_HOST_RE = re.compile(r"^[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?$")
_SENSITIVE_HEADERS = frozenset((
    "authorization",
    "proxy-authorization",
    "cookie",
    "set-cookie",
    "x-api-key",
    "x-auth-token",
    "x-csrf-token",
    "x-xsrf-token",
))


@dataclass(frozen=True)
class ScopePolicy:
    allowed_hosts: tuple[str, ...]
    allowed_ports: tuple[int, ...] = (80, 443)
    allowed_schemes: tuple[str, ...] = ("http", "https")
    allow_private_ips: bool = False
    max_requests: int = 25
    max_redirects: int = 5
    min_delay_s: float = 0.5
    max_response_bytes: int = 500_000
    request_timeout_s: float = 15.0
    container_timeout_s: float = 90.0
    docker_image: str = DEFAULT_WEB_IMAGE
    docker_memory: str = DEFAULT_WEB_MEMORY
    docker_cpus: str = DEFAULT_WEB_CPUS
    docker_pids_limit: int = DEFAULT_WEB_PIDS

    def __post_init__(self) -> None:
        if not self.allowed_hosts:
            raise ValueError("allowed_hosts must contain at least one explicit hostname.")
        norm_hosts: list[str] = []
        for raw in self.allowed_hosts:
            if not isinstance(raw, str):
                raise TypeError(f"Hostname must be str, got {type(raw).__name__}.")
            h = raw.strip().lower().rstrip(".")
            if not h or "*" in h or "/" in h or ":" in h or "@" in h or not _HOST_RE.match(h):
                raise ValueError(f"Invalid exact allowlist hostname: {raw!r}")
            if h not in norm_hosts:
                norm_hosts.append(h)
        object.__setattr__(self, "allowed_hosts", tuple(norm_hosts))

        if not self.allowed_ports:
            raise ValueError("allowed_ports must not be empty.")
        for p in self.allowed_ports:
            if isinstance(p, bool) or not isinstance(p, int) or not (1 <= p <= 65535):
                raise ValueError(f"Invalid allowed port: {p!r}")

        norm_schemes = tuple(s.strip().lower() for s in self.allowed_schemes)
        if not norm_schemes or any(s not in ("http", "https") for s in norm_schemes):
            raise ValueError(f"allowed_schemes must be a subset of ('http', 'https'), got {norm_schemes!r}")
        object.__setattr__(self, "allowed_schemes", norm_schemes)

        if self.max_requests < 1 or self.max_requests > 500:
            raise ValueError("max_requests must be between 1 and 500.")
        if self.max_redirects < 0 or self.max_redirects > 10:
            raise ValueError("max_redirects must be between 0 and 10.")
        if self.min_delay_s < 0.0:
            raise ValueError("min_delay_s must be >= 0.")
        if self.max_response_bytes < 1024:
            raise ValueError("max_response_bytes must be >= 1024.")
        if self.request_timeout_s <= 0 or self.container_timeout_s <= 0:
            raise ValueError("Timeouts must be > 0.")


@dataclass(frozen=True)
class WebSandboxResult:
    container_name: str
    workspace: Path
    log_path: Path
    exit_code: int | None
    timed_out: bool
    elapsed_s: float
    stdout_tail: str
    stderr_tail: str
    command: list[str]
    report_path: Path | None = None
    report: dict[str, Any] | None = None


def _check_ip_allowed(ip_str: str, allow_private: bool) -> None:
    ip = ipaddress.ip_address(ip_str)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if allow_private:
        return
    if not ip.is_global:
        raise ValueError(
            f"Resolved IP {ip_str!r} is non-global/private/reserved and blocked by ScopePolicy."
        )


def validate_url(
    url: str,
    policy: ScopePolicy,
    *,
    resolve_dns: bool = False,
) -> tuple[str, int, list[str]]:
    if not isinstance(url, str) or not url:
        raise ValueError("URL must be a non-empty string.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in url):
        raise ValueError("URL contains control characters.")

    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme not in policy.allowed_schemes:
        raise ValueError(f"Scheme {scheme!r} not in allowed_schemes {policy.allowed_schemes}.")
    if not parts.netloc:
        raise ValueError(f"URL is missing host: {url!r}")
    if "@" in parts.netloc or parts.username is not None or parts.password is not None:
        raise ValueError("Userinfo (user:pass@host) in URLs is not allowed.")

    try:
        explicit_port = parts.port
    except ValueError as exc:
        raise ValueError(f"Invalid port in URL: {url!r}") from exc
    port = explicit_port if explicit_port is not None else (443 if scheme == "https" else 80)

    host = (parts.hostname or "").lower().rstrip(".")
    if not host or host not in policy.allowed_hosts:
        raise ValueError(f"Host {host!r} is outside ScopePolicy.allowed_hosts {policy.allowed_hosts}.")
    if port not in policy.allowed_ports:
        raise ValueError(f"Port {port} is outside ScopePolicy.allowed_ports {policy.allowed_ports}.")

    resolved_ips: list[str] = []
    if resolve_dns:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        seen: set[str] = set()
        for info in infos:
            addr = info[4][0]
            if addr not in seen:
                seen.add(addr)
                _check_ip_allowed(addr, policy.allow_private_ips)
                resolved_ips.append(addr)
        if not resolved_ips:
            raise ValueError(f"DNS returned no addresses for {host!r}.")
    return host, port, resolved_ips


def redact_headers(headers: dict[str, str]) -> dict[str, str]:
    cleaned: dict[str, str] = {}
    for k, v in headers.items():
        if k.lower() in _SENSITIVE_HEADERS:
            cleaned[k] = "[REDACTED]"
        else:
            cleaned[k] = v
    return cleaned


def _tail_text(data: str, limit: int = 4_000) -> str:
    if len(data) <= limit:
        return data
    return "...[truncated]\n" + data[-limit:]


def build_web_docker_argv(
    workspace: Path,
    command: list[str],
    policy: ScopePolicy,
    *,
    container_name: str,
    docker_bin: str = "docker",
    readonly_workspace: bool = False,
    network: str = "bridge",
) -> list[str]:
    if not command:
        raise ValueError("Container command must be non-empty.")
    if network not in ("bridge", "none"):
        raise ValueError(f"Unsupported network mode for web sandbox: {network!r}")
    ws = workspace.resolve()
    mount_mode = "ro" if readonly_workspace else "rw"
    return [
        docker_bin,
        "run",
        "--rm",
        "--name",
        container_name,
        "--network",
        network,
        "--memory",
        policy.docker_memory,
        "--memory-swap",
        policy.docker_memory,
        "--cpus",
        policy.docker_cpus,
        "--pids-limit",
        str(policy.docker_pids_limit),
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--read-only",
        "--tmpfs",
        DEFAULT_TMPFS_SPEC,
        "--user",
        DEFAULT_WEB_USER,
        "--workdir",
        "/workspace",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "HOME=/tmp",
        "-v",
        f"{ws}:/workspace:{mount_mode}",
        policy.docker_image,
        *command,
    ]


def run_container_command(
    workspace: Path,
    command: list[str],
    policy: ScopePolicy,
    *,
    readonly_workspace: bool = False,
    network: str = "bridge",
) -> WebSandboxResult:
    docker_bin = shutil.which("docker")
    if not docker_bin:
        raise RuntimeError("docker binary not found on PATH.")
    ws = workspace.resolve()
    cname = f"gaia-hades-web-{uuid.uuid4().hex[:10]}"
    argv = build_web_docker_argv(
        ws,
        command,
        policy,
        container_name=cname,
        docker_bin=docker_bin,
        readonly_workspace=readonly_workspace,
        network=network,
    )
    log_path = ws / "run.log"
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
    log_path.write_text(combined[:DEFAULT_MAX_LOG_BYTES], encoding="utf-8", newline="\n")
    return WebSandboxResult(
        container_name=cname,
        workspace=ws,
        log_path=log_path,
        exit_code=exit_code,
        timed_out=timed_out,
        elapsed_s=elapsed,
        stdout_tail=_tail_text(stdout_str),
        stderr_tail=_tail_text(stderr_str),
        command=argv,
    )


_RECON_TEMPLATE = r'''
import ipaddress
import json
from pathlib import Path
import socket
import time
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup
import httpx

CFG = json.loads(__SCOPE_CONFIG_JSON__)
ALLOWED_HOSTS = set(CFG["allowed_hosts"])
ALLOWED_PORTS = set(CFG["allowed_ports"])
ALLOWED_SCHEMES = set(CFG["allowed_schemes"])
ALLOW_PRIVATE = bool(CFG["allow_private_ips"])
MAX_REQUESTS = int(CFG["max_requests"])
MAX_REDIRECTS = int(CFG["max_redirects"])
MIN_DELAY_S = float(CFG["min_delay_s"])
MAX_RESP_BYTES = int(CFG["max_response_bytes"])
TIMEOUT_S = float(CFG["request_timeout_s"])
SEEDS = list(CFG["seed_urls"])
EXTRA_HEADERS = dict(CFG["extra_headers"])

SENSITIVE = {
    "authorization",
    "proxy-authorization",
    "cookie",
    "set-cookie",
    "x-api-key",
    "x-auth-token",
    "x-csrf-token",
    "x-xsrf-token",
}
INTERESTING = (
    "strict-transport-security",
    "content-security-policy",
    "x-content-type-options",
    "x-frame-options",
    "referrer-policy",
    "permissions-policy",
    "cross-origin-opener-policy",
    "cross-origin-resource-policy",
    "access-control-allow-origin",
    "access-control-allow-credentials",
    "server",
    "x-powered-by",
    "content-type",
    "location",
)


def check_target(url):
    if any(ord(c) < 32 or ord(c) == 127 for c in url):
        raise ValueError("Control char in URL")
    p = urlsplit(url)
    sch = p.scheme.lower()
    if sch not in ALLOWED_SCHEMES:
        raise ValueError(f"Disallowed scheme: {sch}")
    if "@" in p.netloc or p.username is not None or p.password is not None:
        raise ValueError("Userinfo disallowed")
    port = p.port if p.port is not None else (443 if sch == "https" else 80)
    host = (p.hostname or "").lower().rstrip(".")
    if host not in ALLOWED_HOSTS:
        raise ValueError(f"Out-of-scope host: {host}")
    if port not in ALLOWED_PORTS:
        raise ValueError(f"Disallowed port: {port}")
    ips = []
    seen = set()
    for info in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM):
        addr = info[4][0]
        if addr in seen:
            continue
        seen.add(addr)
        ip = ipaddress.ip_address(addr)
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if not ALLOW_PRIVATE and not ip.is_global:
            raise ValueError(f"Blocked non-global IP: {addr}")
        ips.append(addr)
    return host, port, ips


def parse_cookie_flags(raw_cookies):
    out = []
    for item in raw_cookies:
        segs = [s.strip() for s in item.split(";") if s.strip()]
        if not segs:
            continue
        name = segs[0].split("=", 1)[0].strip()
        flags = {"name": name, "secure": False, "httponly": False, "samesite": None, "domain": None, "path": None}
        for s in segs[1:]:
            low = s.lower()
            if low == "secure":
                flags["secure"] = True
            elif low == "httponly":
                flags["httponly"] = True
            elif low.startswith("samesite="):
                flags["samesite"] = s.split("=", 1)[1].strip()
            elif low.startswith("domain="):
                flags["domain"] = s.split("=", 1)[1].strip()
            elif low.startswith("path="):
                flags["path"] = s.split("=", 1)[1].strip()
        out.append(flags)
    return out


def extract_html_summary(base_url, text):
    soup = BeautifulSoup(text, "html.parser")
    title = soup.title.get_text(strip=True)[:200] if soup.title else None
    forms = []
    for f in soup.find_all("form")[:25]:
        inputs = []
        for inp in f.find_all(["input", "textarea", "select"])[:30]:
            inputs.append({
                "tag": inp.name,
                "name": inp.get("name"),
                "type": inp.get("type"),
                "has_value": bool(inp.get("value")),
            })
        forms.append({
            "action": urljoin(base_url, f.get("action") or "") if f.get("action") else base_url,
            "method": (f.get("method") or "GET").upper(),
            "inputs": inputs,
        })
    scripts = []
    for sc in soup.find_all("script", src=True)[:40]:
        scripts.append(urljoin(base_url, sc["src"]))
    in_scope_links = []
    out_of_scope_hosts = set()
    for a in soup.find_all("a", href=True)[:100]:
        full = urljoin(base_url, a["href"])
        p = urlsplit(full)
        if p.scheme.lower() not in ("http", "https"):
            continue
        h = (p.hostname or "").lower().rstrip(".")
        if h in ALLOWED_HOSTS:
            if full not in in_scope_links and len(in_scope_links) < 40:
                in_scope_links.append(full)
        elif h:
            out_of_scope_hosts.add(h)
    return {
        "title": title,
        "forms": forms,
        "scripts": scripts,
        "in_scope_links": in_scope_links,
        "out_of_scope_hosts": sorted(out_of_scope_hosts)[:30],
    }


results = []
req_count = 0
last_req_t = 0.0
with httpx.Client(
    follow_redirects=False,
    timeout=TIMEOUT_S,
    verify=True,
    trust_env=False,
    headers={"User-Agent": "GAIA-HADES-ScopedRecon/1.0", **EXTRA_HEADERS},
) as client:
    for seed in SEEDS:
        cur = seed
        chain = []
        error = None
        for hop in range(MAX_REDIRECTS + 1):
            if req_count >= MAX_REQUESTS:
                error = f"max_requests ({MAX_REQUESTS}) reached"
                break
            try:
                host, port, ips = check_target(cur)
            except Exception as exc:
                error = f"scope_blocked: {exc}"
                break
            gap = MIN_DELAY_S - (time.monotonic() - last_req_t)
            if req_count > 0 and gap > 0:
                time.sleep(gap)
            req_count += 1
            last_req_t = time.monotonic()
            try:
                with client.stream("GET", cur) as resp:
                    chunks = []
                    total = 0
                    truncated = False
                    for part in resp.iter_bytes(chunk_size=16384):
                        remain = MAX_RESP_BYTES - total
                        if len(part) > remain:
                            chunks.append(part[:remain])
                            total += remain
                            truncated = True
                            break
                        chunks.append(part)
                        total += len(part)
                    body_bytes = b"".join(chunks)
                    hdrs = {}
                    for hk in INTERESTING:
                        if hk in resp.headers:
                            hdrs[hk] = "[REDACTED]" if hk in SENSITIVE else resp.headers[hk]
                    missing = [
                        hk for hk in (
                            "strict-transport-security",
                            "content-security-policy",
                            "x-content-type-options",
                            "x-frame-options",
                            "referrer-policy",
                        ) if hk not in resp.headers
                    ]
                    cookies = parse_cookie_flags(resp.headers.get_list("set-cookie"))
                    ctype = resp.headers.get("content-type", "")
                    html_info = None
                    if "html" in ctype.lower():
                        html_info = extract_html_summary(
                            cur,
                            body_bytes.decode(resp.encoding or "utf-8", errors="replace"),
                        )
                    rec = {
                        "hop": hop,
                        "url": cur,
                        "host": host,
                        "resolved_ips": ips,
                        "status_code": resp.status_code,
                        "bytes_read": total,
                        "truncated": truncated,
                        "headers": hdrs,
                        "missing_security_headers": missing,
                        "cookies_flags_only": cookies,
                        "html": html_info,
                    }
                    chain.append(rec)
                    loc = resp.headers.get("location")
                    if resp.status_code in (301, 302, 303, 307, 308) and loc:
                        cur = urljoin(cur, loc)
                        continue
                    break
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                break
        results.append({"seed_url": seed, "chain": chain, "error": error})

report = {
    "requests_sent": req_count,
    "allowed_hosts": sorted(ALLOWED_HOSTS),
    "results": results,
}
Path("/workspace/recon_report.json").write_text(
    json.dumps(report, ensure_ascii=True, indent=2),
    encoding="utf-8",
    newline="\n",
)
print(f"RECON_DONE requests={req_count} seeds={len(SEEDS)}")
'''


def render_recon_script(
    seed_urls: list[str],
    policy: ScopePolicy,
    *,
    extra_headers: dict[str, str] | None = None,
) -> str:
    payload = {
        "allowed_hosts": list(policy.allowed_hosts),
        "allowed_ports": list(policy.allowed_ports),
        "allowed_schemes": list(policy.allowed_schemes),
        "allow_private_ips": policy.allow_private_ips,
        "max_requests": policy.max_requests,
        "max_redirects": policy.max_redirects,
        "min_delay_s": policy.min_delay_s,
        "max_response_bytes": policy.max_response_bytes,
        "request_timeout_s": policy.request_timeout_s,
        "seed_urls": seed_urls,
        "extra_headers": extra_headers or {},
    }
    return _RECON_TEMPLATE.replace("__SCOPE_CONFIG_JSON__", repr(json.dumps(payload)))


def run_scoped_recon(
    seed_urls: list[str],
    policy: ScopePolicy,
    *,
    workspaces_root: Path | None = None,
    extra_headers: dict[str, str] | None = None,
) -> WebSandboxResult:
    if not seed_urls:
        raise ValueError("seed_urls must be non-empty.")
    for u in seed_urls:
        validate_url(u, policy, resolve_dns=True)

    if workspaces_root is not None:
        ws_root = workspaces_root
    elif DEFAULT_WEB_WORKSPACES_ROOT.is_dir():
        ws_root = DEFAULT_WEB_WORKSPACES_ROOT
    else:
        ws_root = sandbox.DEFAULT_WORKSPACES_ROOT

    sbx_cfg = sandbox.SandboxConfig(workspace_root=ws_root)
    ws = sandbox.create_workspace(sbx_cfg, prefix="hades_web")
    meta_out = {
        "policy": asdict(policy),
        "seed_urls": seed_urls,
        "extra_headers": redact_headers(extra_headers or {}),
    }
    sandbox.stage_file(ws, "scope.json", json.dumps(meta_out, ensure_ascii=True, indent=2))
    sandbox.stage_file(
        ws,
        "_gaia_scope_probe.py",
        render_recon_script(seed_urls, policy, extra_headers=extra_headers),
    )

    res = run_container_command(ws, ["python3", "/workspace/_gaia_scope_probe.py"], policy)
    report_path = ws / "recon_report.json"
    report_data = None
    if report_path.is_file():
        report_data = json.loads(report_path.read_text(encoding="utf-8", errors="replace"))
        return WebSandboxResult(
            container_name=res.container_name,
            workspace=res.workspace,
            log_path=res.log_path,
            exit_code=res.exit_code,
            timed_out=res.timed_out,
            elapsed_s=res.elapsed_s,
            stdout_tail=res.stdout_tail,
            stderr_tail=res.stderr_tail,
            command=res.command,
            report_path=report_path,
            report=report_data,
        )
    return res
