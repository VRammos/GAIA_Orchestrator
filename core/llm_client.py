from collections.abc import Callable
from dataclasses import dataclass
import json
import os
import re
import subprocess
import threading
import time

import httpx

from config import LM_STUDIO_BASE_URL, REQUEST_TIMEOUT_S, AgentProfile, MODELS, ModelSpec

_OPEN_TAG = "<think>"
_CLOSE_TAG = "</think>"
_STANDALONE_CLOSE_THINK_RE = re.compile(
    r"^(.*?)(?:^|\n)[ \t]*</think>[ \t]*(?:\n|$)",
    re.DOTALL,
)


@dataclass(frozen=True)
class LLMResponse:
    text: str
    parsed_json: dict | None
    prompt_tokens: int
    completion_tokens: int
    elapsed_s: float
    tok_per_s: float
    load_time_s: float | None = None
    ttft_s: float | None = None
    first_content_s: float | None = None
    reasoning_text: str = ""
    reasoning_tokens: int = 0
    content_tokens: int = 0
    reasoning_tokens_estimated: bool = False
    finish_reason: str | None = None


class _StreamThinkFilter:
    """Strip leading <think>...</think> blocks and stray leading </think> tags during streaming."""

    def __init__(self) -> None:
        self._state = "prefix"  # "prefix" | "in_think" | "post_tag_ws" | "body"
        self._buf = ""

    def feed(self, chunk: str) -> tuple[str, str]:
        """Return (content_to_emit, reasoning_extracted)."""
        if not chunk:
            return "", ""
        if self._state == "body":
            return chunk, ""

        self._buf += chunk
        emit_parts: list[str] = []
        reason_parts: list[str] = []

        while self._buf:
            if self._state == "prefix":
                stripped = self._buf.lstrip()
                if not stripped:
                    break
                if stripped.startswith(_OPEN_TAG):
                    self._buf = stripped[len(_OPEN_TAG) :]
                    self._state = "in_think"
                    continue
                if stripped.startswith(_CLOSE_TAG):
                    self._buf = stripped[len(_CLOSE_TAG) :]
                    self._state = "post_tag_ws"
                    continue
                if _OPEN_TAG.startswith(stripped) or _CLOSE_TAG.startswith(stripped):
                    break
                emit_parts.append(self._buf)
                self._buf = ""
                self._state = "body"
                break

            if self._state == "post_tag_ws":
                stripped = self._buf.lstrip()
                if not stripped:
                    self._buf = ""
                    break
                self._buf = stripped
                self._state = "prefix"
                continue

            if self._state == "in_think":
                idx = self._buf.find(_CLOSE_TAG)
                if idx != -1:
                    reason_parts.append(self._buf[:idx])
                    self._buf = self._buf[idx + len(_CLOSE_TAG) :]
                    self._state = "post_tag_ws"
                    continue
                hold = 0
                max_check = min(len(_CLOSE_TAG) - 1, len(self._buf))
                for k in range(max_check, 0, -1):
                    if _CLOSE_TAG.startswith(self._buf[-k:]):
                        hold = k
                        break
                if hold:
                    if len(self._buf) > hold:
                        reason_parts.append(self._buf[:-hold])
                        self._buf = self._buf[-hold:]
                    break
                reason_parts.append(self._buf)
                self._buf = ""
                break

        return "".join(emit_parts), "".join(reason_parts)

    def finish(self) -> tuple[str, str]:
        """Flush buffered text at end of stream."""
        rem = self._buf
        self._buf = ""
        if not rem or self._state == "post_tag_ws":
            return "", ""
        if self._state == "in_think":
            return "", rem
        if not rem.strip():
            return "", ""
        return rem, ""


def _join_blocks(*parts: str) -> str:
    return "\n".join(p.strip() for p in parts if p and p.strip())


def _strip_think_tags(
    raw_content: str,
    existing_reasoning: str = "",
    *,
    json_mode: bool = False,
) -> tuple[str, str]:
    """Clean leading think tags and standalone </think> separators."""
    flt = _StreamThinkFilter()
    emitted, extra_r = flt.feed(raw_content)
    tail_emit, tail_r = flt.finish()
    text = emitted + tail_emit
    reasoning_blocks = [existing_reasoning, extra_r + tail_r]

    # Handles chat templates that omit the opening <think>, leaving a standalone </think> line.
    while True:
        match = _STANDALONE_CLOSE_THINK_RE.match(text)
        if not match or match.group(1).count("```") % 2 != 0:
            break
        reasoning_blocks.append(match.group(1))
        text = text[match.end() :].lstrip()

    # In JSON mode, drop inline non-JSON spillover before </think>.
    if json_mode and _CLOSE_TAG in text and not text.lstrip().startswith(("{", "[")):
        before, after = text.rsplit(_CLOSE_TAG, 1)
        reasoning_blocks.append(before)
        text = after.lstrip()

    return text.strip(), _join_blocks(*reasoning_blocks)


def _extract_reported_reasoning_tokens(usage: dict) -> int | None:
    details = usage.get("completion_tokens_details")
    if not isinstance(details, dict):
        return None
    val = details.get("reasoning_tokens")
    if isinstance(val, int) and not isinstance(val, bool):
        return max(0, val)
    return None


def _build_token_counts(
    usage: dict,
    *,
    reasoning_chunks: int = 0,
    content_chunks: int = 0,
) -> tuple[int, int, int, int, bool]:
    """Return (prompt_tokens, completion_tokens, reasoning_tokens, content_tokens, is_estimated)."""
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    raw_completion = int(usage.get("completion_tokens") or 0)
    completion_tokens = raw_completion if raw_completion > 0 else (reasoning_chunks + content_chunks)

    reported_reasoning = _extract_reported_reasoning_tokens(usage)
    if reported_reasoning is not None:
        reasoning_tokens = reported_reasoning
        estimated = False
    elif reasoning_chunks > 0:
        reasoning_tokens = (
            min(reasoning_chunks, completion_tokens) if completion_tokens > 0 else reasoning_chunks
        )
        estimated = True
    else:
        reasoning_tokens = 0
        estimated = False

    content_tokens = max(0, completion_tokens - reasoning_tokens)
    return prompt_tokens, completion_tokens, reasoning_tokens, content_tokens, estimated


class LMStudioClient:
    def __init__(
        self,
        base_url: str = LM_STUDIO_BASE_URL,
        timeout_s: float = REQUEST_TIMEOUT_S,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        api_token = os.environ.get("LM_API_TOKEN")
        headers = {"Authorization": f"Bearer {api_token}"} if api_token else None
        self.client = httpx.Client(
            base_url=base_url,
            timeout=httpx.Timeout(timeout_s),
            headers=headers,
            transport=transport,
        )
        self.loaded_instance_id: str | None = None
        self.loaded_model_key: str | None = None
        self.load_time_seconds: float | None = None

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> "LMStudioClient":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def list_models(self) -> list[dict]:
        resp = self.client.get("/api/v1/models")
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict) or "models" not in data or not isinstance(data["models"], list):
            raise RuntimeError("Unexpected response shape from /api/v1/models")
        return data["models"]

    def load_model(self, spec: ModelSpec) -> str:
        if self.loaded_model_key == spec.model_key and self.loaded_instance_id:
            return self.loaded_instance_id
        if self.loaded_instance_id:
            self.unload_model(self.loaded_instance_id)

        payload: dict = {
            "model": spec.model_key,
            "context_length": spec.context_length,
            "flash_attention": spec.flash_attention,
            "offload_kv_cache_to_gpu": spec.offload_kv_cache_to_gpu,
            "echo_load_config": True,
        }
        if spec.num_experts is not None:
            payload["num_experts"] = spec.num_experts

        start = time.perf_counter()
        resp = self.client.post("/api/v1/models/load", json=payload, timeout=300.0)
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            try:
                body = " ".join(resp.text.split())[:400]
            except Exception:
                body = ""
            if body:
                raise httpx.HTTPStatusError(
                    f"{exc} | body={body}",
                    request=exc.request,
                    response=exc.response,
                ) from exc
            raise
        result = resp.json()
        elapsed = time.perf_counter() - start
        instance_id = result.get("instance_id", "")
        if not instance_id:
            raise RuntimeError("Missing or empty instance_id in load response")

        self.loaded_instance_id = instance_id
        self.loaded_model_key = spec.model_key
        self.load_time_seconds = result.get("load_time_seconds") or elapsed
        return instance_id

    def unload_model(self, instance_id: str | None = None) -> None:
        target_id = instance_id or self.loaded_instance_id
        if not target_id:
            return

        try:
            resp = self.client.post("/api/v1/models/unload", json={"instance_id": target_id})
            resp.raise_for_status()
        except httpx.HTTPError as http_err:
            candidates: list[str] = [target_id]
            if instance_id is None and self.loaded_model_key and self.loaded_model_key != target_id:
                candidates.append(self.loaded_model_key)
            last_cli_err: Exception | None = None
            unloaded = False
            for cand in candidates:
                try:
                    subprocess.run(
                        ["lms", "unload", cand],
                        check=True,
                        capture_output=True,
                        timeout=10,
                    )
                    unloaded = True
                    break
                except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as cli_err:
                    last_cli_err = cli_err
            if not unloaded:
                raise RuntimeError(
                    f"HTTP unload failed ({http_err}) and targeted subprocess unload "
                    f"({candidates}) also failed ({last_cli_err})"
                ) from last_cli_err

        self.loaded_instance_id = None
        self.loaded_model_key = None
        self.load_time_seconds = None

    def _build_chat_payload(
        self,
        instance_id: str,
        agent: AgentProfile,
        system_prompt: str,
        user_prompt: str,
        response_schema: dict | None,
        *,
        stream: bool,
    ) -> dict:
        payload: dict = {
            "model": instance_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": agent.temperature,
        }
        if agent.top_p is not None:
            payload["top_p"] = agent.top_p
        if agent.top_k is not None:
            payload["top_k"] = agent.top_k
        if agent.min_p is not None:
            payload["min_p"] = agent.min_p
        if agent.repeat_penalty is not None:
            payload["repeat_penalty"] = agent.repeat_penalty

        if response_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "response",
                    "strict": True,
                    "schema": response_schema,
                },
            }

        if stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}

        return payload

    def chat(
        self,
        agent: AgentProfile,
        system_prompt: str,
        user_prompt: str,
        response_schema: dict | None = None,
        timeout_s: float = REQUEST_TIMEOUT_S,
        *,
        expect_json: bool | None = None,
        stream: bool = False,
        on_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
        stop_event: threading.Event | None = None,
    ) -> LLMResponse:
        spec = MODELS.get(agent.model_ref)
        if spec is None:
            raise KeyError(f"Model reference '{agent.model_ref}' not found in MODELS")
        instance_id = self.load_model(spec)

        should_parse_json = (response_schema is not None) if expect_json is None else expect_json
        payload = self._build_chat_payload(
            instance_id,
            agent,
            system_prompt,
            user_prompt,
            response_schema,
            stream=stream,
        )

        if stream:
            return self._chat_stream(
                agent,
                payload,
                timeout_s=timeout_s,
                should_parse_json=should_parse_json,
                on_delta=on_delta,
                on_reasoning_delta=on_reasoning_delta,
                stop_event=stop_event,
            )

        start = time.perf_counter()
        try:
            resp = self.client.post("/v1/chat/completions", json=payload, timeout=timeout_s)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"Chat request failed for agent {agent.name} with model {agent.model_ref}: {exc}"
            ) from exc
        result = resp.json()
        elapsed = time.perf_counter() - start

        choices = result.get("choices") or []
        if not choices:
            raise ValueError("No choices returned in chat response")
        choice0 = choices[0]
        message = choice0.get("message") or {}
        raw_content = message.get("content") or ""
        raw_reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        finish_reason = choice0.get("finish_reason")

        text, reasoning_text = _strip_think_tags(
            raw_content,
            raw_reasoning,
            json_mode=should_parse_json,
        )

        parsed_json = None
        if should_parse_json:
            try:
                parsed_json = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Failed to parse JSON response: {exc}") from exc

        usage = result.get("usage") or {}
        prompt_tokens, completion_tokens, reasoning_tokens, content_tokens, is_estimated = (
            _build_token_counts(usage)
        )
        tok_per_s = completion_tokens / elapsed if elapsed > 0 else 0.0

        return LLMResponse(
            text=text,
            parsed_json=parsed_json,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            elapsed_s=elapsed,
            tok_per_s=tok_per_s,
            load_time_s=self.load_time_seconds,
            ttft_s=None,
            first_content_s=None,
            reasoning_text=reasoning_text,
            reasoning_tokens=reasoning_tokens,
            content_tokens=content_tokens,
            reasoning_tokens_estimated=is_estimated,
            finish_reason=finish_reason,
        )

    def _chat_stream(
        self,
        agent: AgentProfile,
        payload: dict,
        *,
        timeout_s: float,
        should_parse_json: bool,
        on_delta: Callable[[str], None] | None,
        on_reasoning_delta: Callable[[str], None] | None,
        stop_event: threading.Event | None = None,
    ) -> LLMResponse:
        think_filter = _StreamThinkFilter()
        emitted_parts: list[str] = []
        reasoning_stream_parts: list[str] = []
        extracted_think_parts: list[str] = []
        usage: dict = {}
        finish_reason: str | None = None
        ttft_s: float | None = None
        first_content_s: float | None = None
        reasoning_chunks = 0
        content_chunks = 0

        start = time.perf_counter()
        try:
            with self.client.stream(
                "POST",
                "/v1/chat/completions",
                json=payload,
                timeout=timeout_s,
            ) as resp:
                if resp.is_error:
                    body = resp.read().decode("utf-8", errors="replace").strip()
                    detail = f" -- {body[:300]}" if body else ""
                    raise RuntimeError(
                        f"Chat stream failed for agent {agent.name} with model {agent.model_ref}: "
                        f"HTTP {resp.status_code}{detail}"
                    )
                for line in resp.iter_lines():
                    if stop_event is not None and stop_event.is_set():
                        finish_reason = 'cancelled'
                        break
                    if time.perf_counter() - start > timeout_s:
                        raise TimeoutError(
                            f"Streaming response exceeded total timeout of {timeout_s:.1f}s"
                        )
                    if not line or line.startswith(":") or not line.startswith("data:"):
                        continue
                    data_str = line[5:].lstrip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError as exc:
                        raise RuntimeError(f"Malformed SSE JSON chunk: {exc}") from exc
                    if isinstance(chunk, dict) and chunk.get("error"):
                        raise RuntimeError(f"Server SSE error: {chunk['error']}")

                    if isinstance(chunk.get("usage"), dict):
                        usage = chunk["usage"]

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    choice0 = choices[0]
                    if choice0.get("finish_reason") is not None:
                        finish_reason = choice0["finish_reason"]

                    delta = choice0.get("delta") or {}
                    r_chunk = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if r_chunk:
                        now_elapsed = time.perf_counter() - start
                        if ttft_s is None:
                            ttft_s = now_elapsed
                        reasoning_chunks += 1
                        reasoning_stream_parts.append(r_chunk)
                        if on_reasoning_delta is not None:
                            on_reasoning_delta(r_chunk)

                    c_chunk = delta.get("content") or ""
                    if c_chunk:
                        now_elapsed = time.perf_counter() - start
                        if ttft_s is None:
                            ttft_s = now_elapsed
                        content_chunks += 1
                        emitted, extracted_r = think_filter.feed(c_chunk)
                        if extracted_r:
                            extracted_think_parts.append(extracted_r)
                        if emitted:
                            if first_content_s is None:
                                first_content_s = now_elapsed
                            emitted_parts.append(emitted)
                            if on_delta is not None:
                                on_delta(emitted)
        except (httpx.HTTPError, TimeoutError) as exc:
            raise RuntimeError(
                f"Chat request failed for agent {agent.name} with model {agent.model_ref}: {exc}"
            ) from exc

        tail_emit, tail_r = think_filter.finish()
        if tail_r:
            extracted_think_parts.append(tail_r)
        if tail_emit:
            if first_content_s is None:
                first_content_s = time.perf_counter() - start
            emitted_parts.append(tail_emit)
            if on_delta is not None:
                on_delta(tail_emit)

        elapsed = time.perf_counter() - start
        raw_reasoning = _join_blocks(
            "".join(reasoning_stream_parts),
            "".join(extracted_think_parts),
        )
        text, reasoning_text = _strip_think_tags(
            "".join(emitted_parts),
            raw_reasoning,
            json_mode=should_parse_json,
        )

        parsed_json = None
        if should_parse_json:
            try:
                parsed_json = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Failed to parse JSON response: {exc}") from exc

        prompt_tokens, completion_tokens, reasoning_tokens, content_tokens, is_estimated = (
            _build_token_counts(
                usage,
                reasoning_chunks=reasoning_chunks,
                content_chunks=content_chunks,
            )
        )
        tok_per_s = completion_tokens / elapsed if elapsed > 0 else 0.0

        return LLMResponse(
            text=text,
            parsed_json=parsed_json,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            elapsed_s=elapsed,
            tok_per_s=tok_per_s,
            load_time_s=self.load_time_seconds,
            ttft_s=ttft_s,
            first_content_s=first_content_s,
            reasoning_text=reasoning_text,
            reasoning_tokens=reasoning_tokens,
            content_tokens=content_tokens,
            reasoning_tokens_estimated=is_estimated,
            finish_reason=finish_reason,
        )