from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Callable, Literal
import uuid

DEFAULT_WORKSPACES_ROOT = Path(__file__).resolve().parent / "sandbox_runs"
DEFAULT_TIMEOUT_S = 15.0
DEFAULT_MAX_OUTPUT_BYTES = 8_000
DEFAULT_MAX_LOG_BYTES = 2_000_000
DEFAULT_DOCKER_IMAGE = "python:3.11-slim"
_MAX_GREP_PATTERN_LEN = 200


@dataclass(frozen=True)
class SandboxConfig:
    workspace_root: Path = DEFAULT_WORKSPACES_ROOT
    timeout_s: float = DEFAULT_TIMEOUT_S
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES
    max_log_bytes: int = DEFAULT_MAX_LOG_BYTES
    docker_image: str = DEFAULT_DOCKER_IMAGE
    docker_memory: str = "512m"
    docker_cpus: str = "1.0"
    docker_pids_limit: int = 128
    docker_network: str = "none"
    tmpfs_size: str = "64m"
    docker_user: str | None = None


@dataclass(frozen=True)
class SandboxResult:
    backend: Literal["subprocess", "docker"]
    exit_code: int | None
    timed_out: bool
    stdout_tail: str
    stderr_tail: str
    log_path: Path
    truncated: bool
    elapsed_s: float
    command: list[str]


def create_workspace(
    config: SandboxConfig | None = None,
    *,
    prefix: str = "run",
) -> Path:
    """Create a unique per-turn sandbox workspace directory."""
    cfg = config or SandboxConfig()
    safe_prefix = re.sub(r"[^a-zA-Z0-9_-]", "_", prefix).strip("_") or "run"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ws = cfg.workspace_root / f"{safe_prefix}_{stamp}_{uuid.uuid4().hex[:8]}"
    ws.mkdir(parents=True, exist_ok=True)
    return ws.resolve()


def _resolve_inside(workspace: Path, rel_path: str) -> Path:
    if not rel_path or not isinstance(rel_path, str):
        raise ValueError("Relative path must be a non-empty string.")
    if "\x00" in rel_path:
        raise ValueError("Path contains null byte.")
    drive, _ = os.path.splitdrive(rel_path)
    if drive or Path(rel_path).is_absolute():
        raise ValueError(f"Absolute paths are not allowed: {rel_path!r}")

    root = workspace.resolve()
    resolved = (root / rel_path).resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise ValueError(f"Path escapes sandbox workspace: {rel_path!r}")
    return resolved


def stage_file(
    workspace: Path,
    rel_path: str,
    content: str | bytes,
) -> Path:
    """Safely write text (UTF-8) or bytes inside the sandbox workspace."""
    dest = _resolve_inside(workspace, rel_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, str):
        dest.write_text(content, encoding="utf-8", newline="\n")
    elif isinstance(content, bytes):
        dest.write_bytes(content)
    else:
        raise TypeError(f"content must be str or bytes, got {type(content).__name__}")
    return dest


def read_slice(
    workspace: Path,
    rel_path: str,
    *,
    start_line: int = 1,
    end_line: int = 120,
    max_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> str:
    """Read a 1-based line range from a workspace file with byte capping."""
    if start_line < 1 or end_line < start_line:
        raise ValueError(
            f"Invalid line range: start_line={start_line}, end_line={end_line}"
        )
    target = _resolve_inside(workspace, rel_path)
    if not target.is_file():
        raise FileNotFoundError(f"File not found in workspace: {rel_path}")

    lines: list[str] = []
    used = 0
    truncated = False
    with target.open("r", encoding="utf-8", errors="replace") as fh:
        for lineno, line in enumerate(fh, start=1):
            if lineno < start_line:
                continue
            if lineno > end_line:
                break
            entry = f"{lineno}: {line.rstrip(chr(13) + chr(10))}"
            entry_bytes = len(entry.encode("utf-8")) + 1
            if used + entry_bytes > max_bytes:
                if not lines:
                    keep = max(16, max_bytes - 32)
                    clipped = entry.encode("utf-8")[:keep].decode("utf-8", errors="ignore")
                    lines.append(clipped + " ...[line truncated]")
                truncated = True
                break
            lines.append(entry)
            used += entry_bytes

    if truncated:
        lines.append(f"[truncated at {max_bytes} bytes]")
    return "\n".join(lines)


def grep_file(
    workspace: Path,
    rel_path: str,
    pattern: str,
    *,
    max_matches: int = 50,
    ignore_case: bool = False,
    literal: bool = False,
) -> str:
    """Search a workspace file line-by-line and return matching numbered lines."""
    if not pattern or len(pattern) > _MAX_GREP_PATTERN_LEN:
        raise ValueError(
            f"Pattern length must be between 1 and {_MAX_GREP_PATTERN_LEN} characters."
        )
    if max_matches < 1:
        raise ValueError("max_matches must be >= 1.")

    target = _resolve_inside(workspace, rel_path)
    if not target.is_file():
        raise FileNotFoundError(f"File not found in workspace: {rel_path}")

    if literal:
        needle = pattern.lower() if ignore_case else pattern
        matcher = lambda s: needle in (s.lower() if ignore_case else s)
    else:
        flags = re.IGNORECASE if ignore_case else 0
        try:
            compiled = re.compile(pattern, flags)
        except re.error as exc:
            raise ValueError(f"Invalid regex pattern: {exc}") from exc
        matcher = lambda s: compiled.search(s) is not None

    matches: list[str] = []
    truncated = False
    with target.open("r", encoding="utf-8", errors="replace") as fh:
        for lineno, line in enumerate(fh, start=1):
            clean = line.rstrip("\r\n")
            if matcher(clean):
                if len(matches) >= max_matches:
                    truncated = True
                    break
                matches.append(f"{lineno}: {clean}")

    if truncated:
        matches.append(f"[stopped after {max_matches} matches]")
    return "\n".join(matches)


def _next_log_path(workspace: Path) -> Path:
    idx = 1
    while True:
        candidate = workspace / f"run_{idx:02d}.log"
        if not candidate.exists():
            return candidate
        idx += 1


def _minimal_env(tmp_dir: Path) -> dict[str, str]:
    tmp_str = str(tmp_dir)
    env: dict[str, str] = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        "TEMP": tmp_str,
        "TMP": tmp_str,
        "TMPDIR": tmp_str,
    }
    if os.name == "nt":
        for key in ("SYSTEMROOT", "WINDIR"):
            val = os.environ.get(key)
            if val:
                env[key] = val
    return env


def _kill_process_tree(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            pass
    if proc.poll() is None:
        try:
            proc.kill()
        except OSError:
            pass


def _copy_bounded(src: Path, dst_fh, limit_bytes: int) -> bool:
    if not src.exists():
        return False
    copied = 0
    truncated = False
    with src.open("rb") as src_fh:
        while True:
            remaining = limit_bytes - copied
            if remaining <= 0:
                if src_fh.read(1):
                    truncated = True
                break
            chunk = src_fh.read(min(65_536, remaining))
            if not chunk:
                break
            dst_fh.write(chunk)
            copied += len(chunk)
    return truncated


def _read_tail_utf8(path: Path, max_bytes: int) -> tuple[str, bool]:
    if not path.exists():
        return "", False
    size = path.stat().st_size
    if size == 0:
        return "", False
    if max_bytes <= 0:
        return "", True
    truncated = size > max_bytes
    with path.open("rb") as fh:
        if truncated:
            fh.seek(size - max_bytes)
        data = fh.read(max_bytes)
    text = data.decode("utf-8", errors="replace")
    if truncated and text.startswith("\ufffd"):
        text = text.lstrip("\ufffd")
    return text, truncated


def _run_monitored_process(
    *,
    backend: Literal["subprocess", "docker"],
    cmd: list[str],
    workspace: Path,
    timeout_s: float,
    max_output_bytes: int,
    max_log_bytes: int,
    env: dict[str, str] | None,
    on_abort: Callable[[], None] | None = None,
) -> SandboxResult:
    ws = workspace.resolve()
    ws.mkdir(parents=True, exist_ok=True)
    log_path = _next_log_path(ws)
    token = uuid.uuid4().hex[:8]
    raw_out = ws / f".tmp_stdout_{token}.log"
    raw_err = ws / f".tmp_stderr_{token}.log"

    timed_out = False
    overflow = False
    exit_code: int | None = None
    start = time.perf_counter()

    out_fh = raw_out.open("wb")
    err_fh = raw_err.open("wb")
    proc: subprocess.Popen[bytes] | None = None
    try:
        popen_kwargs: dict = {
            "cwd": str(ws),
            "env": env,
            "stdin": subprocess.DEVNULL,
            "stdout": out_fh,
            "stderr": err_fh,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

        proc = subprocess.Popen(cmd, **popen_kwargs)
        while proc.poll() is None:
            if time.perf_counter() - start >= timeout_s:
                timed_out = True
                break
            out_sz = raw_out.stat().st_size if raw_out.exists() else 0
            err_sz = raw_err.stat().st_size if raw_err.exists() else 0
            if out_sz + err_sz > max_log_bytes:
                overflow = True
                break
            time.sleep(0.05)

        if timed_out or overflow:
            if on_abort is not None:
                on_abort()
            _kill_process_tree(proc)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            exit_code = None if timed_out else proc.returncode
        else:
            exit_code = proc.returncode
    finally:
        out_fh.close()
        err_fh.close()

    elapsed_s = time.perf_counter() - start
    per_stream_cap = max(1_024, max_log_bytes // 2)
    log_truncated = False

    try:
        with log_path.open("wb") as log_fh:
            header = (
                f"=== BACKEND: {backend} | EXIT: {exit_code} | "
                f"TIMED_OUT: {timed_out} | OVERFLOW: {overflow} | "
                f"ELAPSED: {elapsed_s:.3f}s ===\n"
                f"=== COMMAND: {cmd!r} ===\n\n"
                "=== STDOUT ===\n"
            ).encode("utf-8")
            log_fh.write(header)
            if _copy_bounded(raw_out, log_fh, per_stream_cap):
                log_fh.write(b"\n[stdout truncated in log]\n")
                log_truncated = True
            log_fh.write(b"\n=== STDERR ===\n")
            if _copy_bounded(raw_err, log_fh, per_stream_cap):
                log_fh.write(b"\n[stderr truncated in log]\n")
                log_truncated = True

        stdout_tail, out_trunc = _read_tail_utf8(raw_out, max_output_bytes)
        stderr_tail, err_trunc = _read_tail_utf8(raw_err, max_output_bytes)
    finally:
        for tmp_path in (raw_out, raw_err):
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    return SandboxResult(
        backend=backend,
        exit_code=exit_code,
        timed_out=timed_out,
        stdout_tail=stdout_tail,
        stderr_tail=stderr_tail,
        log_path=log_path,
        truncated=out_trunc or err_trunc or log_truncated or overflow,
        elapsed_s=elapsed_s,
        command=cmd,
    )


class SubprocessBackend:
    """Lightweight workspace-isolated Python runner (NOT OS-level containment)."""

    name: Literal["subprocess"] = "subprocess"

    def __init__(self, config: SandboxConfig | None = None) -> None:
        self.config = config or SandboxConfig()

    def run_python_code(
        self,
        workspace: Path,
        code: str,
        *,
        filename: str = "check.py",
        timeout_s: float | None = None,
        allow_workspace_imports: bool = False,
    ) -> SandboxResult:
        script_path = stage_file(workspace, filename, code)
        flags = (
            ["-E", "-s", "-B", "-X", "utf8"]
            if allow_workspace_imports
            else ["-I", "-B", "-X", "utf8"]
        )
        cmd = [sys.executable, *flags, str(script_path)]
        tmp_dir = workspace.resolve() / ".tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        return _run_monitored_process(
            backend="subprocess",
            cmd=cmd,
            workspace=workspace,
            timeout_s=self.config.timeout_s if timeout_s is None else timeout_s,
            max_output_bytes=self.config.max_output_bytes,
            max_log_bytes=self.config.max_log_bytes,
            env=_minimal_env(tmp_dir),
        )

    def run_command(self, workspace: Path, argv: list[str], **kwargs) -> SandboxResult:
        raise PermissionError(
            "SubprocessBackend only executes Python checks; arbitrary commands require DockerBackend."
        )


class DockerBackend:
    """Hardened ephemeral Docker container runner for untrusted checks and lab tools."""

    name: Literal["docker"] = "docker"

    def __init__(self, config: SandboxConfig | None = None) -> None:
        self.config = config or SandboxConfig()
        self._docker_bin = shutil.which("docker")

    def is_available(self, *, check_daemon: bool = True) -> bool:
        self._docker_bin = shutil.which("docker")
        if not self._docker_bin:
            return False
        if not check_daemon:
            return True
        try:
            res = subprocess.run(
                [self._docker_bin, "info"],
                capture_output=True,
                timeout=5,
                check=False,
            )
            return res.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def build_docker_argv(
        self,
        workspace: Path,
        argv: list[str],
        *,
        container_name: str,
        network: str | None = None,
        image: str | None = None,
        read_only: bool = True,
    ) -> list[str]:
        if (
            not argv
            or not isinstance(argv[0], str)
            or not argv[0]
            or not all(isinstance(a, str) for a in argv)
        ):
            raise ValueError(
                "argv must be a non-empty list of strings with a non-empty executable."
            )
        effective_network = self.config.docker_network if network is None else network
        effective_image = self.config.docker_image if image is None else image
        cmd = [
            self._docker_bin or "docker",
            "run",
            "--rm",
            "--name",
            container_name,
            "--network",
            effective_network,
            "--memory",
            self.config.docker_memory,
            "--memory-swap",
            self.config.docker_memory,
            "--cpus",
            self.config.docker_cpus,
            "--pids-limit",
            str(self.config.docker_pids_limit),
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--tmpfs",
            f"/tmp:rw,noexec,nosuid,size={self.config.tmpfs_size}",
            "--workdir",
            "/workspace",
            "-v",
            f"{workspace.resolve()}:/workspace:rw",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "PYTHONUTF8=1",
        ]
        if read_only:
            cmd.append("--read-only")
        if self.config.docker_user:
            cmd.extend(["--user", self.config.docker_user])
        cmd.append(effective_image)
        cmd.extend(argv)
        return cmd

    def run_command(
        self,
        workspace: Path,
        argv: list[str],
        *,
        timeout_s: float | None = None,
        network: str | None = None,
        image: str | None = None,
        read_only: bool = True,
    ) -> SandboxResult:
        self._docker_bin = shutil.which("docker")
        if not self._docker_bin:
            raise RuntimeError(
                "Docker CLI not found on PATH. Install Docker Desktop (WSL 2 backend) "
                "or run Python checks with SubprocessBackend."
            )
        container_name = f"gaia-sbx-{uuid.uuid4().hex[:12]}"
        cmd = self.build_docker_argv(
            workspace,
            argv,
            container_name=container_name,
            network=network,
            image=image,
            read_only=read_only,
        )

        def _cleanup_container() -> None:
            try:
                subprocess.run(
                    [self._docker_bin, "rm", "-f", container_name],
                    capture_output=True,
                    timeout=10,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                pass

        return _run_monitored_process(
            backend="docker",
            cmd=cmd,
            workspace=workspace,
            timeout_s=self.config.timeout_s if timeout_s is None else timeout_s,
            max_output_bytes=self.config.max_output_bytes,
            max_log_bytes=self.config.max_log_bytes,
            env=None,
            on_abort=_cleanup_container,
        )

    def run_python_code(
        self,
        workspace: Path,
        code: str,
        *,
        filename: str = "check.py",
        timeout_s: float | None = None,
        allow_workspace_imports: bool = False,
    ) -> SandboxResult:
        dest = stage_file(workspace, filename, code)
        rel_posix = dest.relative_to(workspace.resolve()).as_posix()
        flags = (
            ["-E", "-s", "-B", "-X", "utf8"]
            if allow_workspace_imports
            else ["-I", "-B", "-X", "utf8"]
        )
        return self.run_command(
            workspace,
            ["python", *flags, f"/workspace/{rel_posix}"],
            timeout_s=timeout_s,
        )


def create_backend(
    mode: Literal["subprocess", "docker", "auto"] = "auto",
    config: SandboxConfig | None = None,
) -> SubprocessBackend | DockerBackend:
    """Instantiate the requested sandbox backend ('auto' prefers Docker when running)."""
    cfg = config or SandboxConfig()
    if mode == "subprocess":
        return SubprocessBackend(cfg)
    if mode == "docker":
        return DockerBackend(cfg)
    if mode == "auto":
        docker = DockerBackend(cfg)
        return docker if docker.is_available() else SubprocessBackend(cfg)
    raise ValueError(f"Unknown sandbox mode: {mode!r}")