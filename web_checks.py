from __future__ import annotations

from dataclasses import asdict, dataclass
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
import web_sandbox as ws

ProfileName = Literal["recon", "light_attack", "attack", "targeted"]

PROFILES: tuple[ProfileName, ...] = ("recon", "light_attack", "attack", "targeted")
TARGETED_CHECKS: tuple[str, ...] = (
    "tls_audit",
    "cors_matrix",
    "graphql_check",
    "jwt_inspect",
    "auth_diff",
    "header_smuggle_check",
    "openapi_diff",
    "security_txt_dns",
)
WORDLISTS_ROOT = Path(r"D:\GAIA_Arena\wordlists")
MAX_WORDLIST_BYTES = 20_000_000
_WORDLIST_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,100}\.txt$")
_HDR_NAME_RE = re.compile(r"^[A-Za-z0-9-]+$")

PROFILE_META: dict[str, dict[str, Any]] = {
    "recon": {
        "label": "Recon (Passive)",
        "risk": "low",
        "needs_confirm": False,
        "needs_typed_host": False,
        "default_max_requests": 25,
        "default_min_delay_s": 0.5,
        "description": "DNS, TLS cert, redirects, headers, cookie flags, forms, robots/sitemap/security.txt, passive JS scan.",
    },
    "light_attack": {
        "label": "Light Attack (Safe Active)",
        "risk": "medium",
        "needs_confirm": True,
        "needs_typed_host": False,
        "default_max_requests": 60,
        "default_min_delay_s": 0.4,
        "description": "Recon + OPTIONS/TRACE, CORS/X-Forwarded-Host checks, soft-404 baseline, ~22 curated paths, benign canary.",
    },
    "attack": {
        "label": "Attack (Bounded Active)",
        "risk": "high",
        "needs_confirm": True,
        "needs_typed_host": True,
        "default_max_requests": 180,
        "default_min_delay_s": 0.25,
        "description": "Light attack + optional D: wordlist, SQL/XSS/LFI error/reflection heuristics, CSRF check, 5-req rate-limit check.",
    },
    "targeted": {
        "label": "Targeted (Specific Tests)",
        "risk": "high",
        "needs_confirm": True,
        "needs_typed_host": True,
        "default_max_requests": 80,
        "default_min_delay_s": 0.3,
        "description": "Run selected focused tests (TLS protocols, CORS matrix, GraphQL, JWT offline, auth diff, proxy headers, OpenAPI, DNS).",
    },
}


@dataclass(frozen=True)
class CheckRequest:
    seed_url: str
    profile: ProfileName = "recon"
    extra_hosts: tuple[str, ...] = ()
    extra_ports: tuple[int, ...] = ()
    allow_private_ips: bool = False
    max_requests: int | None = None
    min_delay_s: float | None = None
    container_timeout_s: float = 150.0
    targeted_checks: tuple[str, ...] = ()
    wordlist_name: str | None = None
    probe_url: str | None = None
    raw_jwt: str | None = None
    auth_header_a: str | None = None
    auth_header_b: str | None = None
    confirm_scope: bool = False
    typed_host_confirm: str = ""


def _parse_header_line(raw: str | None) -> tuple[str, str] | None:
    if not raw or not raw.strip():
        return None
    line = raw.strip()
    if "\r" in line or "\n" in line or "\x00" in line:
        raise ValueError("Header line contains invalid control characters.")
    if ":" not in line:
        raise ValueError("Auth header must use 'Header-Name: value' format.")
    name, val = line.split(":", 1)
    name = name.strip()
    val = val.strip()
    if not name or not _HDR_NAME_RE.match(name):
        raise ValueError(f"Invalid HTTP header name: {name!r}")
    if not val:
        raise ValueError(f"Empty value for header: {name!r}")
    return name, val


def resolve_wordlist(name: str | None) -> Path | None:
    if not name or not name.strip():
        return None
    clean = name.strip()
    if not _WORDLIST_NAME_RE.match(clean):
        raise ValueError(f"Invalid wordlist filename (expected simple *.txt): {clean!r}")
    root = WORDLISTS_ROOT.resolve()
    resolved = (root / clean).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("Wordlist path escapes D:\\GAIA_Arena\\wordlists.")
    if not resolved.is_file():
        raise ValueError(f"Wordlist not found: {resolved}")
    size = resolved.stat().st_size
    if size > MAX_WORDLIST_BYTES:
        raise ValueError(f"Wordlist exceeds {MAX_WORDLIST_BYTES} bytes limit ({size} bytes).")
    return resolved


def list_wordlists() -> list[dict[str, Any]]:
    if not WORDLISTS_ROOT.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(WORDLISTS_ROOT.glob("*.txt")):
        if p.is_file() and _WORDLIST_NAME_RE.match(p.name):
            out.append({"name": p.name, "bytes": p.stat().st_size})
    return out


def build_policy_and_validate(req: CheckRequest) -> tuple[ws.ScopePolicy, str, int, Path | None, bool]:
    if req.profile not in PROFILES:
        raise ValueError(f"Unsupported profile: {req.profile!r}")
    meta = PROFILE_META[req.profile]

    if meta["needs_confirm"] and not req.confirm_scope:
        raise ValueError(f"Profile {req.profile!r} requires confirm_scope=True.")

    parts = urlsplit((req.seed_url or "").strip())
    if parts.scheme.lower() not in ("http", "https"):
        raise ValueError("seed_url must start with http:// or https://")
    seed_host = (parts.hostname or "").lower().rstrip(".")
    if not seed_host:
        raise ValueError("seed_url is missing a hostname.")
    seed_port = parts.port if parts.port is not None else (443 if parts.scheme.lower() == "https" else 80)

    if meta["needs_typed_host"]:
        typed = (req.typed_host_confirm or "").strip().lower().rstrip(".")
        if typed != seed_host:
            raise ValueError(
                f"Profile {req.profile!r} requires typed_host_confirm matching {seed_host!r}."
            )

    hosts: list[str] = [seed_host]
    for h in req.extra_hosts:
        hl = (h or "").strip().lower().rstrip(".")
        if hl and hl not in hosts:
            hosts.append(hl)

    ports: list[int] = [seed_port]
    for p in req.extra_ports:
        if p not in ports:
            ports.append(p)

    selected_targeted: list[str] = []
    if req.profile == "targeted":
        for ck in req.targeted_checks:
            c = ck.strip().lower()
            if c not in TARGETED_CHECKS:
                raise ValueError(f"Unknown targeted check: {ck!r}")
            if c not in selected_targeted:
                selected_targeted.append(c)
        if not selected_targeted:
            raise ValueError("Select at least one check for profile='targeted'.")
        if "jwt_inspect" in selected_targeted and not (req.raw_jwt and req.raw_jwt.strip()):
            raise ValueError("targeted check 'jwt_inspect' requires raw_jwt.")

    max_req = req.max_requests if req.max_requests is not None else int(meta["default_max_requests"])
    delay = req.min_delay_s if req.min_delay_s is not None else float(meta["default_min_delay_s"])

    policy = ws.ScopePolicy(
        allowed_hosts=tuple(hosts),
        allowed_ports=tuple(ports),
        allow_private_ips=req.allow_private_ips,
        max_requests=max_req,
        min_delay_s=delay,
        container_timeout_s=req.container_timeout_s,
    )

    ws.validate_url(req.seed_url.strip(), policy, resolve_dns=False)
    if req.probe_url and req.probe_url.strip():
        ws.validate_url(req.probe_url.strip(), policy, resolve_dns=False)

    # Validate header lines early
    _parse_header_line(req.auth_header_a)
    _parse_header_line(req.auth_header_b)

    wl_path = resolve_wordlist(req.wordlist_name) if req.profile == "attack" else None
    offline_only = (req.profile == "targeted" and selected_targeted == ["jwt_inspect"])
    return policy, seed_host, seed_port, wl_path, offline_only


def build_compact_triage_json(report: dict[str, Any], *, max_bytes: int = 50_000) -> str:
    raw = json.dumps(report, ensure_ascii=True, indent=2)
    if len(raw.encode("utf-8")) <= max_bytes:
        return raw
    slim = {
        "profile": report.get("profile"),
        "seed_url": report.get("seed_url"),
        "requests_sent": report.get("requests_sent"),
        "rate_limited": report.get("rate_limited"),
        "findings": (report.get("findings") or [])[:60],
        "recon_summary": [],
        "active_summary": report.get("active"),
        "targeted_summary": report.get("targeted"),
        "note": "Compacted to fit Web UI attachment limit; full JSON remains on D:.",
    }
    recon = report.get("recon") or {}
    for hop in recon.get("chain") or []:
        h = hop.get("html") or {}
        slim["recon_summary"].append({
            "url": hop.get("url"),
            "status_code": hop.get("status_code"),
            "headers": hop.get("headers"),
            "missing_security_headers": hop.get("missing_security_headers"),
            "cookies_flags_only": hop.get("cookies_flags_only"),
            "forms_count": len(h.get("forms") or []),
            "forms": (h.get("forms") or [])[:8],
            "scripts": (h.get("scripts") or [])[:12],
        })
    slim_txt = json.dumps(slim, ensure_ascii=True, indent=2)
    if len(slim_txt.encode("utf-8")) <= max_bytes:
        return slim_txt
    return slim_txt[: max_bytes - 64] + "\n... [truncated for attachment]"


_PROBE_SCRIPT = r'''
import base64
from datetime import datetime, timezone
import hashlib
import ipaddress
import json
from pathlib import Path
import re
import secrets
import socket
import ssl
import subprocess
import time
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

from bs4 import BeautifulSoup
import httpx

JOB = json.loads(Path("/workspace/_gaia_job.json").read_text(encoding="utf-8"))
PROFILE = JOB["profile"]
SEED_URL = JOB["seed_url"]
PROBE_URL = JOB.get("probe_url") or SEED_URL
ALLOWED_HOSTS = set(JOB["allowed_hosts"])
ALLOWED_PORTS = set(JOB["allowed_ports"])
ALLOWED_SCHEMES = set(JOB["allowed_schemes"])
ALLOW_PRIVATE = bool(JOB["allow_private_ips"])
MAX_REQUESTS = int(JOB["max_requests"])
MAX_REDIRECTS = int(JOB["max_redirects"])
MIN_DELAY_S = float(JOB["min_delay_s"])
MAX_RESP_BYTES = int(JOB["max_response_bytes"])
TIMEOUT_S = float(JOB["request_timeout_s"])
TARGETED = list(JOB.get("targeted_checks") or [])
HAS_WORDLIST = bool(JOB.get("has_wordlist"))
AUTH_A = JOB.get("auth_header_a")
AUTH_B = JOB.get("auth_header_b")
RAW_JWT = JOB.get("raw_jwt")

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
    "access-control-allow-methods",
    "access-control-allow-headers",
    "server",
    "x-powered-by",
    "content-type",
    "location",
    "cache-control",
    "retry-after",
    "x-ratelimit-limit",
    "x-ratelimit-remaining",
    "allow",
)
CURATED_PATHS = (
    "/.git/HEAD",
    "/.env",
    "/.env.example",
    "/swagger.json",
    "/openapi.json",
    "/api-docs",
    "/graphql",
    "/actuator",
    "/actuator/health",
    "/actuator/env",
    "/server-status",
    "/phpinfo.php",
    "/info.php",
    "/wp-login.php",
    "/admin",
    "/login",
    "/config.json",
    "/backup.zip",
    "/.htaccess",
    "/crossdomain.xml",
    "/package.json",
    "/api/health",
)
SQL_ERROR_PATTERNS = (
    "sql syntax",
    "mysql_fetch",
    "you have an error in your sql",
    "pg_query",
    "postgresql",
    "unterminated quoted string",
    "sqlite3.operationalerror",
    "sqlite error",
    "odbc sql server",
    "ora-00933",
    "ora-01756",
    "syntax error at or near",
)
SECRET_REGEXES = (
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,48}\b")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
)
API_PATH_RE = re.compile(r"""["'](/api/[A-Za-z0-9_./{}-]{1,80})["']""")
LFI_HINT_PARAMS = ("file", "path", "page", "template", "doc", "lang", "include", "view")

STATE = {
    "req_count": 0,
    "last_req_t": 0.0,
    "consecutive_429": 0,
    "rate_limited": False,
    "errors": [],
}
FINDINGS = []


def add_finding(severity, check, title, url, evidence=""):
    FINDINGS.append({
        "severity": severity,
        "check": check,
        "title": title,
        "url": url,
        "evidence": str(evidence)[:300],
    })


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


def do_request(client, method, url, *, headers=None, json_body=None, min_delay_override=None):
    if STATE["rate_limited"]:
        return None, "rate_limited"
    if STATE["req_count"] >= MAX_REQUESTS:
        return None, f"max_requests ({MAX_REQUESTS}) reached"
    try:
        host, port, ips = check_target(url)
    except Exception as exc:
        return None, f"scope_blocked: {exc}"
    delay = MIN_DELAY_S if min_delay_override is None else min_delay_override
    gap = delay - (time.monotonic() - STATE["last_req_t"])
    if STATE["req_count"] > 0 and gap > 0:
        time.sleep(gap)
    STATE["req_count"] += 1
    STATE["last_req_t"] = time.monotonic()
    try:
        with client.stream(method, url, headers=headers, json=json_body) as resp:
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
            text = body_bytes.decode(resp.encoding or "utf-8", errors="replace")
            if resp.status_code == 429:
                STATE["consecutive_429"] += 1
                if STATE["consecutive_429"] >= 2:
                    STATE["rate_limited"] = True
                    add_finding("info", "rate_limit", "Target returned repeated 429; active checks halted", url, resp.headers.get("retry-after", ""))
            else:
                STATE["consecutive_429"] = 0
            hdrs = {}
            for hk in INTERESTING:
                if hk in resp.headers:
                    hdrs[hk] = "[REDACTED]" if hk in SENSITIVE else resp.headers[hk]
            return {
                "url": url,
                "host": host,
                "resolved_ips": ips,
                "status_code": resp.status_code,
                "bytes_read": total,
                "truncated": truncated,
                "headers": hdrs,
                "raw_set_cookie": resp.headers.get_list("set-cookie"),
                "content_type": resp.headers.get("content-type", ""),
                "location": resp.headers.get("location"),
                "text": text,
                "sha12": hashlib.sha256(body_bytes).hexdigest()[:12],
            }, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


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
    scripts = [urljoin(base_url, sc["src"]) for sc in soup.find_all("script", src=True)[:40]]
    in_scope_links = []
    out_of_scope_hosts = set()
    for a in soup.find_all("a", href=True)[:120]:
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


def inspect_tls(host, port):
    info = {"host": host, "port": port, "verified": False, "verify_error": None}
    try:
        ctx = ssl.create_default_context()
        with socket.create_connection((host, port), timeout=8) as sock:
            with ctx.wrap_socket(sock, server_hostname=host) as ssock:
                cert = ssock.getpeercert()
                info["verified"] = True
                info["protocol"] = ssock.version()
                info["cipher"] = ssock.cipher()
                info["subject"] = dict(x[0] for x in cert.get("subject", ()))
                info["issuer"] = dict(x[0] for x in cert.get("issuer", ()))
                info["not_after"] = cert.get("notAfter")
                info["sans"] = [v for k, v in cert.get("subjectAltName", ()) if k == "DNS"][:25]
                if info["not_after"]:
                    dt = datetime.strptime(info["not_after"], "%b %d %H:%M:%S %Y %Z").replace(tzinfo=timezone.utc)
                    days = (dt - datetime.now(timezone.utc)).days
                    info["days_until_expiry"] = days
                    if days < 14:
                        add_finding("medium", "tls", "Certificate expiring soon", f"https://{host}:{port}", f"days={days}")
    except ssl.SSLError as exc:
        info["verify_error"] = str(exc)
        add_finding("medium", "tls", "TLS verification failed", f"https://{host}:{port}", str(exc))
    except OSError as exc:
        info["verify_error"] = f"{type(exc).__name__}: {exc}"
    return info


def run_recon(client, seed_url):
    cur = seed_url
    chain = []
    error = None
    last_html = None
    for hop in range(MAX_REDIRECTS + 1):
        resp, err = do_request(client, "GET", cur)
        if err:
            error = err
            break
        missing = [
            hk for hk in (
                "strict-transport-security",
                "content-security-policy",
                "x-content-type-options",
                "x-frame-options",
                "referrer-policy",
            ) if hk not in resp["headers"]
        ]
        cookies = parse_cookie_flags(resp["raw_set_cookie"])
        html_info = None
        if "html" in resp["content_type"].lower():
            html_info = extract_html_summary(cur, resp["text"])
            last_html = html_info
        rec = {
            "hop": hop,
            "url": cur,
            "host": resp["host"],
            "resolved_ips": resp["resolved_ips"],
            "status_code": resp["status_code"],
            "bytes_read": resp["bytes_read"],
            "truncated": resp["truncated"],
            "headers": resp["headers"],
            "missing_security_headers": missing,
            "cookies_flags_only": cookies,
            "html": html_info,
        }
        chain.append(rec)
        if resp["status_code"] in (301, 302, 303, 307, 308) and resp["location"]:
            cur = urljoin(cur, resp["location"])
            continue
        if missing:
            add_finding("low", "headers", f"Missing {len(missing)} security header(s)", cur, ", ".join(missing))
        for ck in cookies:
            if cur.startswith("https://") and not ck["secure"]:
                add_finding("medium", "cookie", f"Cookie missing Secure flag: {ck['name']}", cur, str(ck))
            if not ck["httponly"]:
                add_finding("low", "cookie", f"Cookie missing HttpOnly flag: {ck['name']}", cur, str(ck))
        for leak in ("server", "x-powered-by"):
            if leak in resp["headers"]:
                add_finding("info", "fingerprint", f"Version/tech header exposed: {leak}", cur, resp["headers"][leak])
        break

    sp = urlsplit(cur)
    base_origin = f"{sp.scheme}://{sp.netloc}"
    tls_info = None
    if sp.scheme.lower() == "https":
        tls_info = inspect_tls(sp.hostname, sp.port or 443)

    discovery = {}
    for dpath in ("/robots.txt", "/sitemap.xml", "/.well-known/security.txt"):
        durl = base_origin + dpath
        r, err = do_request(client, "GET", durl)
        if err:
            discovery[dpath] = {"error": err}
            continue
        entry = {"status_code": r["status_code"], "bytes_read": r["bytes_read"]}
        if r["status_code"] == 200 and dpath == "/robots.txt":
            entry["disallow"] = [ln.strip() for ln in r["text"].splitlines() if ln.lower().startswith("disallow:")][:30]
        elif r["status_code"] == 200 and dpath == "/sitemap.xml":
            entry["loc_count"] = r["text"].lower().count("<loc>")
        discovery[dpath] = entry

    js_summary = []
    if last_html:
        vendor_hints = (
            "react", "angular", "jquery", "vue", "bootstrap", "lodash",
            "axios", "moment", "polyfill", "modernizr", "vendor", "popper",
            "rxjs", "zone.js", "core-js", "dompurify",
        )
        in_scope_scripts = []
        seen_sc = set()
        for sc_url in last_html["scripts"]:
            if sc_url in seen_sc:
                continue
            sc_host = (urlsplit(sc_url).hostname or "").lower().rstrip(".")
            if sc_host not in ALLOWED_HOSTS:
                continue
            seen_sc.add(sc_url)
            low_path = (urlsplit(sc_url).path or "").lower()
            is_vendor = any(vh in low_path for vh in vendor_hints)
            in_scope_scripts.append((1 if is_vendor else 0, sc_url))
        in_scope_scripts.sort(key=lambda pair: pair[0])
        checked_js = 0
        max_js = 10
        for is_vendor, sc_url in in_scope_scripts:
            if checked_js >= max_js or STATE["rate_limited"] or STATE["req_count"] >= MAX_REQUESTS:
                break
            r, err = do_request(client, "GET", sc_url)
            checked_js += 1
            if err or r["status_code"] != 200:
                continue
            api_paths = sorted(set(API_PATH_RE.findall(r["text"])))[:25]
            secret_hits = []
            for label, rx in SECRET_REGEXES:
                for m in rx.finditer(r["text"]):
                    val = m.group(0)
                    secret_hits.append({"rule": label, "hint": val[:6] + "...[REDACTED]"})
                    add_finding("high", "js_secret", f"Possible {label} in JS bundle", sc_url, val[:6] + "...[REDACTED]")
                    if len(secret_hits) >= 5:
                        break
            js_summary.append({
                "url": sc_url,
                "is_vendor": bool(is_vendor),
                "api_paths": api_paths,
                "secret_hints": secret_hits,
            })

    return {
        "final_url": cur,
        "base_origin": base_origin,
        "chain": chain,
        "error": error,
        "tls": tls_info,
        "discovery": discovery,
        "js_summary": js_summary,
    }


def make_soft404_baseline(client, base_origin):
    fake_path = f"/__gaia_404_{secrets.token_hex(6)}"
    r, err = do_request(client, "GET", base_origin + fake_path)
    if err or r is None:
        return None
    return {"status_code": r["status_code"], "bytes_read": r["bytes_read"], "sha12": r["sha12"]}


def is_interesting_path(resp, baseline):
    st = resp["status_code"]
    if st not in (200, 201, 204, 301, 302, 307, 308, 401, 403):
        return False
    if baseline and st == baseline["status_code"] and st == 200:
        if resp["sha12"] == baseline["sha12"]:
            return False
        diff = abs(resp["bytes_read"] - baseline["bytes_read"])
        thresh = max(120, int(baseline["bytes_read"] * 0.15))
        if diff <= thresh:
            return False
    return True


def run_light_attack(client, recon_data):
    base = recon_data["base_origin"]
    final_url = recon_data["final_url"]
    out = {"methods": {}, "cors_probe": {}, "xfh_probe": {}, "canary": {}, "paths_found": []}

    r_opt, err = do_request(client, "OPTIONS", final_url)
    if r_opt:
        out["methods"]["OPTIONS"] = {
            "status_code": r_opt["status_code"],
            "allow": r_opt["headers"].get("allow"),
            "acam": r_opt["headers"].get("access-control-allow-methods"),
        }
    elif err:
        out["methods"]["OPTIONS_error"] = err

    r_tr, _ = do_request(client, "TRACE", final_url, headers={"X-Gaia-Trace": "check123"})
    if r_tr:
        trace_echo = (r_tr["status_code"] == 200 and "check123" in r_tr["text"])
        out["methods"]["TRACE"] = {"status_code": r_tr["status_code"], "echoed": trace_echo}
        if trace_echo:
            add_finding("medium", "http_trace", "HTTP TRACE echoes request headers", final_url, "status=200")

    for orig in ("https://gaia-cors-probe.invalid", "null"):
        r_c, _ = do_request(client, "GET", final_url, headers={"Origin": orig})
        if r_c:
            acao = r_c["headers"].get("access-control-allow-origin")
            acac = r_c["headers"].get("access-control-allow-credentials")
            out["cors_probe"][orig] = {"status_code": r_c["status_code"], "acao": acao, "acac": acac}
            if acao == orig:
                sev = "high" if str(acac).lower() == "true" else "medium"
                add_finding(sev, "cors", f"CORS reflects arbitrary Origin ({orig})", final_url, f"acao={acao} acac={acac}")

    r_xfh, _ = do_request(client, "GET", final_url, headers={"X-Forwarded-Host": "gaia-host-probe.invalid"})
    if r_xfh:
        ref_loc = "gaia-host-probe.invalid" in (r_xfh["location"] or "")
        ref_body = "gaia-host-probe.invalid" in r_xfh["text"]
        out["xfh_probe"] = {"status_code": r_xfh["status_code"], "reflected_location": ref_loc, "reflected_body": ref_body}
        if ref_loc or ref_body:
            add_finding("medium", "host_header", "X-Forwarded-Host reflected in response", final_url, f"loc={ref_loc} body={ref_body}")

    canary = f"gaiacnr{secrets.token_hex(4)}"
    sp = urlsplit(final_url)
    qs = parse_qsl(sp.query, keep_blank_values=True)
    qs.append(("gaia_probe", canary))
    canary_url = urlunsplit((sp.scheme, sp.netloc, sp.path or "/", urlencode(qs), ""))
    r_cn, _ = do_request(client, "GET", canary_url)
    if r_cn:
        refl = canary in r_cn["text"]
        out["canary"] = {"url": canary_url, "status_code": r_cn["status_code"], "reflected": refl}
        if refl:
            add_finding("info", "reflection", "Benign canary query parameter reflected in response", canary_url, canary)

    baseline = make_soft404_baseline(client, base)
    out["soft404_baseline"] = baseline
    for path in CURATED_PATHS:
        if STATE["rate_limited"] or STATE["req_count"] >= MAX_REQUESTS:
            break
        r_p, _ = do_request(client, "GET", base + path)
        if not r_p:
            continue
        if not is_interesting_path(r_p, baseline):
            continue
        note = ""
        if path == "/.git/HEAD" and "ref: refs/" in r_p["text"]:
            note = "git HEAD exposed"
            add_finding("high", "exposure", "Exposed .git/HEAD repository metadata", r_p["url"], r_p["text"][:80])
        elif path == "/.env" and "=" in r_p["text"] and "html" not in r_p["content_type"].lower():
            note = "env-like content"
            add_finding("high", "exposure", "Possible exposed .env file", r_p["url"], f"bytes={r_p['bytes_read']}")
        elif r_p["status_code"] == 200 and path in ("/swagger.json", "/openapi.json", "/actuator/env", "/phpinfo.php"):
            add_finding("medium", "exposure", f"Interesting endpoint accessible: {path}", r_p["url"], f"status=200 bytes={r_p['bytes_read']}")
        out["paths_found"].append({
            "path": path,
            "status_code": r_p["status_code"],
            "bytes_read": r_p["bytes_read"],
            "note": note,
        })
    return out


def run_attack_extras(client, recon_data, light_data):
    base = recon_data["base_origin"]
    baseline = light_data.get("soft404_baseline")
    extras = {"wordlist_hits": [], "csrf_flags": [], "param_probes": [], "rate_limit_burst": []}

    wl_file = Path("/wordlists/list.txt")
    if HAS_WORDLIST and wl_file.is_file():
        lines = wl_file.read_text(encoding="utf-8", errors="replace").splitlines()
        for raw in lines:
            if STATE["rate_limited"] or STATE["req_count"] >= MAX_REQUESTS - 10:
                break
            entry = raw.strip().lstrip("/")
            if not entry or entry.startswith("#") or " " in entry:
                continue
            r_w, _ = do_request(client, "GET", f"{base}/{entry}")
            if r_w and is_interesting_path(r_w, baseline):
                extras["wordlist_hits"].append({
                    "path": f"/{entry}",
                    "status_code": r_w["status_code"],
                    "bytes_read": r_w["bytes_read"],
                })

    # CSRF check on discovered POST forms
    for hop in recon_data.get("chain") or []:
        html_info = hop.get("html") or {}
        for form in html_info.get("forms") or []:
            if form.get("method") == "POST":
                names = [str(inp.get("name") or "").lower() for inp in form.get("inputs") or []]
                has_csrf = any(any(tok in nm for tok in ("csrf", "xsrf", "token", "nonce")) for nm in names)
                if not has_csrf:
                    item = {"action": form.get("action"), "inputs": names[:12]}
                    extras["csrf_flags"].append(item)
                    add_finding("medium", "csrf", "POST form missing obvious CSRF token input", form.get("action") or recon_data["final_url"], str(names[:10]))

    # Choose URL with query params for bounded detection probes
    candidate_urls = [PROBE_URL]
    for hop in recon_data.get("chain") or []:
        h = hop.get("html") or {}
        for lnk in h.get("in_scope_links") or []:
            if "?" in lnk and lnk not in candidate_urls:
                candidate_urls.append(lnk)

    param_target = next((u for u in candidate_urls if urlsplit(u).query), None)
    if param_target:
        sp = urlsplit(param_target)
        qpairs = parse_qsl(sp.query, keep_blank_values=True)[:4]
        base_r, _ = do_request(client, "GET", param_target)
        base_len = base_r["bytes_read"] if base_r else 0
        for pname, pval in qpairs:
            if STATE["rate_limited"] or STATE["req_count"] >= MAX_REQUESTS - 6:
                break
            probe_rec = {"param": pname, "url": param_target, "sql_error": False, "xss_unescaped": False, "lfi_hint": False}

            # 1. SQL error-signature heuristic (single quote)
            mod_q = [(k, (v + "'") if k == pname else v) for k, v in qpairs]
            u_sql = urlunsplit((sp.scheme, sp.netloc, sp.path, urlencode(mod_q), ""))
            r_sql, _ = do_request(client, "GET", u_sql)
            if r_sql:
                low_t = r_sql["text"].lower()
                matched_pat = next((pat for pat in SQL_ERROR_PATTERNS if pat in low_t), None)
                if matched_pat:
                    probe_rec["sql_error"] = True
                    add_finding("high", "sqli_hint", f"SQL error pattern triggered on param {pname!r}", u_sql, matched_pat)
                elif base_r and r_sql["status_code"] >= 500 and base_r["status_code"] < 500:
                    probe_rec["sql_error"] = True
                    add_finding("medium", "sqli_hint", f"Single-quote caused 5xx on param {pname!r}", u_sql, f"{base_r['status_code']}->{r_sql['status_code']}")

            # 2. Harmless reflection metachar check (no JS payload)
            tag_tok = f"gaiaxss{secrets.token_hex(3)}<g>"
            mod_x = [(k, tag_tok if k == pname else v) for k, v in qpairs]
            u_xss = urlunsplit((sp.scheme, sp.netloc, sp.path, urlencode(mod_x), ""))
            r_xss, _ = do_request(client, "GET", u_xss)
            if r_xss and "html" in r_xss["content_type"].lower() and tag_tok in r_xss["text"]:
                probe_rec["xss_unescaped"] = True
                add_finding("high", "xss_hint", f"Unescaped '<g>' reflected on param {pname!r}", u_xss, tag_tok)

            # 3. Nonexistent relative traversal check on path-like params
            if any(h in pname.lower() for h in LFI_HINT_PARAMS):
                mod_l = [(k, "../../etc/gaia_nonexistent_test" if k == pname else v) for k, v in qpairs]
                u_lfi = urlunsplit((sp.scheme, sp.netloc, sp.path, urlencode(mod_l), ""))
                r_lfi, _ = do_request(client, "GET", u_lfi)
                if r_lfi and ("no such file" in r_lfi["text"].lower() or "failed to open stream" in r_lfi["text"].lower()):
                    probe_rec["lfi_hint"] = True
                    add_finding("high", "lfi_hint", f"File-open error on traversal probe for param {pname!r}", u_lfi, "path error leaked")
            extras["param_probes"].append(probe_rec)

    # Gentle 5-request rate-limit observation
    for i in range(5):
        if STATE["rate_limited"] or STATE["req_count"] >= MAX_REQUESTS:
            break
        rb, _ = do_request(client, "HEAD", recon_data["final_url"], min_delay_override=0.05)
        if rb:
            extras["rate_limit_burst"].append({
                "i": i + 1,
                "status": rb["status_code"],
                "retry_after": rb["headers"].get("retry-after"),
                "ratelimit_rem": rb["headers"].get("x-ratelimit-remaining"),
            })
    return extras


def inspect_jwt_offline(token):
    parts = token.strip().split(".")
    if len(parts) != 3:
        return {"valid_format": False, "error": f"Expected 3 segments, got {len(parts)}"}
    def b64j(seg):
        pad = "=" * ((4 - len(seg) % 4) % 4)
        return json.loads(base64.urlsafe_b64decode(seg + pad).decode("utf-8", errors="replace"))
    hdr = b64j(parts[0])
    pay = b64j(parts[1])
    sig_present = bool(parts[2])
    alg = str(hdr.get("alg", ""))
    notes = []
    if alg.lower() == "none":
        notes.append(("high", "JWT uses alg=none"))
        add_finding("high", "jwt", "JWT header specifies alg=none", "offline", str(hdr))
    if not sig_present:
        notes.append(("high", "JWT signature segment is empty"))
        add_finding("high", "jwt", "JWT signature is empty", "offline", "empty sig")
    for rh in ("jku", "x5u", "jwk", "kid"):
        if rh in hdr:
            notes.append(("medium", f"Header contains {rh!r}; review server validation"))
            add_finding("medium", "jwt", f"JWT header includes {rh!r}", "offline", rh)
    now_ts = int(time.time())
    exp = pay.get("exp")
    iat = pay.get("iat")
    if exp is None:
        notes.append(("medium", "Missing exp claim"))
        add_finding("medium", "jwt", "JWT missing exp claim", "offline", "")
    elif isinstance(exp, (int, float)):
        if exp < now_ts:
            notes.append(("info", "Token already expired"))
        if isinstance(iat, (int, float)) and (exp - iat) > 86400 * 7:
            notes.append(("low", f"Long lifetime: {int((exp - iat) / 3600)}h"))
    for miss in ("iss", "aud"):
        if miss not in pay:
            notes.append(("low", f"Missing {miss} claim"))
    red_pay = {
        k: ("[REDACTED]" if any(w in k.lower() for w in ("pass", "secret", "token", "key")) else v)
        for k, v in pay.items()
    }
    return {
        "valid_format": True,
        "header": hdr,
        "payload_claims": red_pay,
        "signature_bytes": len(parts[2]),
        "signature_redacted": True,
        "notes": [{"severity": s, "detail": d} for s, d in notes],
    }


def collect_json_keys(obj, prefix="", out=None):
    if out is None:
        out = set()
    if len(out) >= 50:
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            full = f"{prefix}.{k}" if prefix else str(k)
            out.add(full)
            if isinstance(v, (dict, list)):
                collect_json_keys(v, full, out)
    elif isinstance(obj, list) and obj:
        collect_json_keys(obj[0], f"{prefix}[]", out)
    return out


def run_targeted_checks(client):
    results = {}
    sp = urlsplit(SEED_URL)
    host = (sp.hostname or "").lower().rstrip(".")
    port = sp.port or (443 if sp.scheme.lower() == "https" else 80)
    base_origin = f"{sp.scheme}://{sp.netloc}"

    for ck in TARGETED:
        if ck == "jwt_inspect":
            results[ck] = inspect_jwt_offline(RAW_JWT or "")
        elif ck == "tls_audit":
            tls_res = {"cert": inspect_tls(host, port) if sp.scheme.lower() == "https" else None, "protocols": []}
            if sp.scheme.lower() == "https":
                for flag in ("-tls1", "-tls1_1", "-tls1_2", "-tls1_3"):
                    proc = subprocess.run(
                        ["openssl", "s_client", "-connect", f"{host}:{port}", "-servername", host, flag, "-brief"],
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=8,
                        check=False,
                    )
                    txt = (proc.stdout or "") + "\n" + (proc.stderr or "")
                    accepted = (proc.returncode == 0) and ("Protocol version:" in txt or "CONNECTION ESTABLISHED" in txt or "Cipher:" in txt)
                    tls_res["protocols"].append({"flag": flag, "accepted": accepted, "rc": proc.returncode})
                    if flag in ("-tls1", "-tls1_1") and accepted:
                        add_finding("medium", "tls_legacy", f"Legacy TLS accepted ({flag})", f"https://{host}:{port}", "negotiated")
            results[ck] = tls_res
        elif ck == "cors_matrix":
            origins = (
                "https://evil.invalid",
                "null",
                f"https://{host}.evil.invalid",
                f"https://sub.{host}",
                f"http://{host}",
                f"https://evil{host}",
            )
            rows = []
            for orig in origins:
                r, _ = do_request(client, "GET", PROBE_URL, headers={"Origin": orig})
                if r:
                    acao = r["headers"].get("access-control-allow-origin")
                    acac = r["headers"].get("access-control-allow-credentials")
                    rows.append({"origin": orig, "status": r["status_code"], "acao": acao, "acac": acac})
                    if acao == orig:
                        sev = "high" if str(acac).lower() == "true" else "medium"
                        add_finding(sev, "cors_matrix", f"Reflected Origin: {orig}", PROBE_URL, f"acao={acao} acac={acac}")
            results[ck] = rows
        elif ck == "graphql_check":
            gurl = PROBE_URL if "graphql" in PROBE_URL.lower() else (base_origin + "/graphql")
            r_tn, _ = do_request(client, "POST", gurl, json_body={"query": "{__typename}"})
            r_in, _ = do_request(client, "POST", gurl, json_body={"query": "{__schema{queryType{name}}}"})
            intro_open = bool(r_in and r_in["status_code"] == 200 and "__schema" in r_in["text"])
            if intro_open:
                add_finding("medium", "graphql", "GraphQL introspection appears enabled", gurl, "status=200")
            results[ck] = {
                "url": gurl,
                "typename_status": r_tn["status_code"] if r_tn else None,
                "introspection_status": r_in["status_code"] if r_in else None,
                "introspection_open": intro_open,
            }
        elif ck == "auth_diff":
            contexts = [("unauth", {})]
            if AUTH_A:
                contexts.append(("auth_a", {AUTH_A[0]: AUTH_A[1]}))
            if AUTH_B:
                contexts.append(("auth_b", {AUTH_B[0]: AUTH_B[1]}))
            rows = []
            by_label = {}
            for label, hdrs in contexts:
                r, err = do_request(client, "GET", PROBE_URL, headers=hdrs)
                if not r:
                    rows.append({"context": label, "error": err})
                    continue
                keys = []
                if "json" in r["content_type"].lower():
                    try:
                        keys = sorted(collect_json_keys(json.loads(r["text"])))[:50]
                    except Exception:
                        keys = []
                rec = {
                    "context": label,
                    "status": r["status_code"],
                    "bytes_read": r["bytes_read"],
                    "sha12": r["sha12"],
                    "json_keys": keys,
                }
                rows.append(rec)
                by_label[label] = rec
            if "auth_a" in by_label and by_label["auth_a"]["status"] == 200:
                for cmp_lbl in ("unauth", "auth_b"):
                    if cmp_lbl in by_label and by_label[cmp_lbl]["status"] == 200:
                        if by_label[cmp_lbl]["sha12"] == by_label["auth_a"]["sha12"]:
                            add_finding("high", "auth_diff", f"{cmp_lbl} returned identical 200 body hash as auth_a", PROBE_URL, "manual IDOR/BOLA check")
                        elif by_label["auth_a"]["json_keys"] and by_label[cmp_lbl]["json_keys"] == by_label["auth_a"]["json_keys"]:
                            add_finding("medium", "auth_diff", f"{cmp_lbl} returned same JSON key schema as auth_a", PROBE_URL, "verify authorization manually")
            results[ck] = rows
        elif ck == "header_smuggle_check":
            base_r, _ = do_request(client, "GET", PROBE_URL)
            base_st = base_r["status_code"] if base_r else None
            rows = []
            for hname, hval in (
                ("X-Forwarded-Proto", "http"),
                ("X-Original-URL", "/admin"),
                ("X-Rewrite-URL", "/admin"),
                ("Forwarded", "host=gaia-probe.invalid;proto=https"),
            ):
                r, _ = do_request(client, "GET", PROBE_URL, headers={hname: hval})
                if r:
                    changed = (base_st is not None and r["status_code"] != base_st)
                    rows.append({"header": hname, "status": r["status_code"], "baseline_status": base_st, "changed": changed})
                    if changed:
                        add_finding("medium", "proxy_headers", f"Status shifted with {hname}", PROBE_URL, f"{base_st}->{r['status_code']}")
            results[ck] = rows
        elif ck == "openapi_diff":
            targets = [PROBE_URL] if any(k in PROBE_URL.lower() for k in ("openapi", "swagger")) else [base_origin + "/openapi.json", base_origin + "/swagger.json"]
            found = None
            for u in targets:
                r, _ = do_request(client, "GET", u)
                if r and r["status_code"] == 200:
                    try:
                        doc = json.loads(r["text"])
                        paths = doc.get("paths") or {}
                        endpoints = []
                        for pth, ops in list(paths.items())[:60]:
                            if isinstance(ops, dict):
                                endpoints.append({"path": pth, "methods": [m.upper() for m in ops.keys() if m.lower() in ("get", "post", "put", "patch", "delete", "options")]})
                        found = {"url": u, "title": (doc.get("info") or {}).get("title"), "endpoint_count": len(paths), "endpoints": endpoints}
                        add_finding("info", "openapi", "Public OpenAPI/Swagger spec accessible", u, f"paths={len(paths)}")
                        break
                    except Exception:
                        pass
            results[ck] = found or {"found": False, "checked": targets}
        elif ck == "security_txt_dns":
            dns_out = {}
            for rtype in ("A", "AAAA", "CNAME", "MX", "TXT"):
                proc = subprocess.run(
                    ["dig", "+short", "+time=3", "+tries=1", host, rtype],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=6,
                    check=False,
                )
                dns_out[rtype] = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()][:15]
            r_st, _ = do_request(client, "GET", base_origin + "/.well-known/security.txt")
            results[ck] = {
                "dns": dns_out,
                "security_txt_status": r_st["status_code"] if r_st else None,
            }
    return results


report = {
    "profile": PROFILE,
    "seed_url": SEED_URL,
    "allowed_hosts": sorted(ALLOWED_HOSTS),
    "started_utc": datetime.now(timezone.utc).isoformat(),
    "requests_sent": 0,
    "rate_limited": False,
    "recon": None,
    "active": None,
    "attack": None,
    "targeted": None,
    "findings": FINDINGS,
}

with httpx.Client(
    follow_redirects=False,
    timeout=TIMEOUT_S,
    verify=True,
    trust_env=False,
    headers={"User-Agent": "GAIA-HADES-WebChecks/1.0"},
) as client:
    if PROFILE in ("recon", "light_attack", "attack"):
        recon_data = run_recon(client, SEED_URL)
        report["recon"] = recon_data
        if PROFILE in ("light_attack", "attack"):
            light_data = run_light_attack(client, recon_data)
            report["active"] = light_data
            if PROFILE == "attack":
                report["attack"] = run_attack_extras(client, recon_data, light_data)
    elif PROFILE == "targeted":
        report["targeted"] = run_targeted_checks(client)

report["requests_sent"] = STATE["req_count"]
report["rate_limited"] = STATE["rate_limited"]

Path("/workspace/report.json").write_text(
    json.dumps(report, ensure_ascii=True, indent=2),
    encoding="utf-8",
    newline="\n",
)
print(f"HADES_CHECK_DONE profile={PROFILE} requests={STATE['req_count']} findings={len(FINDINGS)} rate_limited={STATE['rate_limited']}")
'''


def _run_docker_with_mounts(
    workspace: Path,
    command: list[str],
    policy: ws.ScopePolicy,
    *,
    network: str,
    wordlist_path: Path | None = None,
) -> ws.WebSandboxResult:
    docker_bin = shutil.which("docker")
    if not docker_bin:
        raise RuntimeError("docker binary not found on PATH.")
    cname = f"gaia-hades-web-{uuid.uuid4().hex[:10]}"
    argv = ws.build_web_docker_argv(
        workspace,
        command,
        policy,
        container_name=cname,
        docker_bin=docker_bin,
        network=network,
    )
    if wordlist_path is not None:
        insert_at = len(argv) - len(command) - 1
        argv[insert_at:insert_at] = ["-v", f"{wordlist_path.resolve()}:/wordlists/list.txt:ro"]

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


def run_profile(
    req: CheckRequest,
    *,
    workspaces_root: Path | None = None,
) -> ws.WebSandboxResult:
    policy, _seed_host, _seed_port, wl_path, offline_only = build_policy_and_validate(req)
    if not offline_only:
        ws.validate_url(req.seed_url.strip(), policy, resolve_dns=True)

    if workspaces_root is not None:
        ws_root = workspaces_root
    elif ws.DEFAULT_WEB_WORKSPACES_ROOT.is_dir():
        ws_root = ws.DEFAULT_WEB_WORKSPACES_ROOT
    else:
        ws_root = sandbox.DEFAULT_WORKSPACES_ROOT

    sbx_cfg = sandbox.SandboxConfig(workspace_root=ws_root)
    run_dir = sandbox.create_workspace(sbx_cfg, prefix="hades_web")

    auth_a = _parse_header_line(req.auth_header_a)
    auth_b = _parse_header_line(req.auth_header_b)

    scope_meta = {
        "profile": req.profile,
        "seed_url": req.seed_url.strip(),
        "probe_url": (req.probe_url or "").strip() or None,
        "targeted_checks": list(req.targeted_checks),
        "wordlist": wl_path.name if wl_path else None,
        "policy": asdict(policy),
        "offline_only": offline_only,
        "auth_headers_supplied": {
            "auth_a": auth_a[0] if auth_a else None,
            "auth_b": auth_b[0] if auth_b else None,
        },
    }
    sandbox.stage_file(run_dir, "scope.json", json.dumps(scope_meta, ensure_ascii=True, indent=2))
    sandbox.stage_file(run_dir, "_gaia_check_probe.py", _PROBE_SCRIPT)

    job_payload = {
        "profile": req.profile,
        "seed_url": req.seed_url.strip(),
        "probe_url": (req.probe_url or "").strip() or None,
        "allowed_hosts": list(policy.allowed_hosts),
        "allowed_ports": list(policy.allowed_ports),
        "allowed_schemes": list(policy.allowed_schemes),
        "allow_private_ips": policy.allow_private_ips,
        "max_requests": policy.max_requests,
        "max_redirects": policy.max_redirects,
        "min_delay_s": policy.min_delay_s,
        "max_response_bytes": policy.max_response_bytes,
        "request_timeout_s": policy.request_timeout_s,
        "targeted_checks": list(req.targeted_checks),
        "has_wordlist": wl_path is not None,
        "auth_header_a": list(auth_a) if auth_a else None,
        "auth_header_b": list(auth_b) if auth_b else None,
        "raw_jwt": (req.raw_jwt or "").strip() or None,
    }
    job_path = run_dir / "_gaia_job.json"
    sandbox.stage_file(run_dir, "_gaia_job.json", json.dumps(job_payload, ensure_ascii=True))

    try:
        res = _run_docker_with_mounts(
            run_dir,
            ["python3", "/workspace/_gaia_check_probe.py"],
            policy,
            network="none" if offline_only else "bridge",
            wordlist_path=wl_path,
        )
    finally:
        # Remove transient job file holding any auth header / JWT token
        job_path.unlink(missing_ok=True)

    report_path = run_dir / "report.json"
    report_data = None
    if report_path.is_file():
        report_data = json.loads(report_path.read_text(encoding="utf-8", errors="replace"))
        return ws.WebSandboxResult(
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
