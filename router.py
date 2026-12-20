from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Literal

from config import AGENTS, load_prompt
from llm_client import LMStudioClient

TARGET_AGENTS: tuple[str, ...] = (
    "elisabet",
    "hephaestus",
    "minerva",
    "hades",
    "apollo",
    "poseidon",
)
EXPLICIT_TAGS: frozenset[str] = frozenset((*TARGET_AGENTS, "gaia"))
VALID_CONFIDENCE: frozenset[str] = frozenset(("high", "medium", "low"))
REQUIRED_KEYS: frozenset[str] = frozenset(
    ("agent_sequence", "objective_en", "confidence", "reason")
)
MAX_GAIA_AGENTS = 3
MAX_EXPLICIT_AGENTS = MAX_GAIA_AGENTS
DEFAULT_MAX_RETRIES = 2

_LEADING_TAG_RE = re.compile(r"^@([a-zA-Z_]+)(?=$|[\s,:])")

GAIA_ROUTE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "agent_sequence": {
            "type": "array",
            "items": {"type": "string", "enum": list(TARGET_AGENTS)},
        },
        "objective_en": {"type": "string"},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "reason": {"type": "string"},
    },
    "required": ["agent_sequence", "objective_en", "confidence", "reason"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class RoutePlan:
    agent_sequence: list[str]
    objective_en: str
    original_request: str
    confidence: Literal["high", "medium", "low"]
    reason: str
    mode: Literal["explicit", "gaia"]
    needs_confirmation: bool = False
    load_time_s: float = 0.0
    elapsed_s: float = 0.0
    tok_per_s: float = 0.0
    ttft_s: float | None = None
    first_content_s: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    content_tokens: int = 0
    reasoning_tokens_estimated: bool = False
    finish_reason: str | None = None
    reasoning_chars: int = 0


def parse_explicit_tags(raw_request: str) -> tuple[list[str], str] | None:
    """Peel one or more leading @agent tags while preserving remaining text."""
    text = raw_request.strip()
    if not text:
        raise ValueError("User request is empty.")

    tags: list[str] = []
    remaining = text
    while True:
        match = _LEADING_TAG_RE.match(remaining)
        if not match:
            break
        candidate = match.group(1).lower()
        if candidate not in EXPLICIT_TAGS:
            break
        if candidate not in tags:
            tags.append(candidate)
        remaining = remaining[match.end() :].lstrip(" \t\r\n,:")

    if not tags:
        return None
    if not remaining:
        raise ValueError(f"Request text is empty after tag(s): {tags}")
    return tags, remaining


def _build_gaia_prompt(request_text: str, retry_error: str | None = None) -> str:
    prompt = (
        "Classify the request below and return strictly one JSON object with these keys:\n"
        f'- "agent_sequence": array of 1 to {MAX_GAIA_AGENTS} unique target names from '
        f"{list(TARGET_AGENTS)} in execution order\n"
        '- "objective_en": concise technical English instruction preserving all paths, '
        "flags, identifiers, error strings, and protocol names verbatim\n"
        '- "confidence": one of "high", "medium", or "low"\n'
        '- "reason": one short sentence explaining the routing choice\n\n'
        f"User request:\n{request_text}"
    )
    if retry_error:
        prompt += (
            f"\n\nPrevious JSON failed validation: {retry_error}\n"
            "Return a corrected JSON object matching every requirement above."
        )
    return prompt


def _validate_gaia_payload(
    data: Any,
) -> tuple[list[str], str, Literal["high", "medium", "low"], str]:
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object, got {type(data).__name__}.")

    extra = set(data.keys()) - REQUIRED_KEYS
    missing = REQUIRED_KEYS - set(data.keys())
    if missing or extra:
        raise ValueError(f"Invalid keys (missing={sorted(missing)}, extra={sorted(extra)}).")

    raw_seq = data["agent_sequence"]
    if not isinstance(raw_seq, list) or not raw_seq:
        raise ValueError("'agent_sequence' must be a non-empty list.")

    seq: list[str] = []
    for item in raw_seq:
        if not isinstance(item, str):
            raise ValueError(f"Agent name must be string, got {type(item).__name__}.")
        name = item.strip().lower()
        if name not in TARGET_AGENTS or name not in AGENTS:
            raise ValueError(f"Invalid or unconfigured target agent: {item!r}.")
        if name not in seq:
            seq.append(name)

    if not (1 <= len(seq) <= MAX_GAIA_AGENTS):
        raise ValueError(
            f"'agent_sequence' must contain 1 to {MAX_GAIA_AGENTS} unique agents, got {seq}."
        )

    objective_en = data["objective_en"]
    if not isinstance(objective_en, str) or not objective_en.strip():
        raise ValueError("'objective_en' must be a non-empty string.")

    confidence = data["confidence"]
    if confidence not in VALID_CONFIDENCE:
        raise ValueError(f"Invalid 'confidence': {confidence!r}.")

    reason = data["reason"]
    if not isinstance(reason, str):
        raise ValueError(f"'reason' must be a string, got {type(reason).__name__}.")

    return seq, objective_en.strip(), confidence, reason.strip()


def route(
    client: LMStudioClient,
    user_request: str,
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
    timeout_s: float = 120.0,
    stream: bool = False,
    strict_explicit_limit: bool = False,
) -> RoutePlan:
    """Resolve explicit @agent tags locally, or delegate untagged requests to GAIA."""
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0.")

    original = user_request.strip()
    if not original:
        raise ValueError("User request is empty.")

    parsed = parse_explicit_tags(original)
    gaia_input = original
    if parsed is not None:
        tags, remaining = parsed
        target_tags = [t for t in tags if t != "gaia"]
        if target_tags:
            for name in target_tags:
                if name not in AGENTS:
                    raise ValueError(f"Explicit target agent not configured: {name!r}.")
            exceeds_limit = len(target_tags) > MAX_EXPLICIT_AGENTS
            if exceeds_limit and strict_explicit_limit:
                raise ValueError(
                    f"Too many explicit agents ({len(target_tags)} > max {MAX_EXPLICIT_AGENTS}): "
                    f"{target_tags}. Pass at most {MAX_EXPLICIT_AGENTS} tags or split the request."
                )
            reason = f"Explicit tag override: {', '.join('@' + t for t in target_tags)}"
            if exceeds_limit:
                reason += f" (exceeds limit of {MAX_EXPLICIT_AGENTS}; confirmation required)"
            return RoutePlan(
                agent_sequence=target_tags,
                objective_en=remaining,
                original_request=original,
                confidence="high",
                reason=reason,
                mode="explicit",
                needs_confirmation=exceeds_limit,
            )
        gaia_input = remaining

    gaia_profile = AGENTS["gaia"]
    system_prompt = load_prompt(gaia_profile)
    last_error: ValueError | None = None

    for attempt in range(max_retries + 1):
        retry_hint = str(last_error) if attempt > 0 and last_error is not None else None
        chat_kwargs: dict[str, Any] = {
            "agent": gaia_profile,
            "system_prompt": system_prompt,
            "user_prompt": _build_gaia_prompt(gaia_input, retry_hint),
            "response_schema": GAIA_ROUTE_SCHEMA,
            "timeout_s": timeout_s,
        }
        if stream:
            chat_kwargs["stream"] = True
        try:
            resp = client.chat(**chat_kwargs)
            seq, objective_en, confidence, reason = _validate_gaia_payload(resp.parsed_json)
        except ValueError as exc:
            last_error = exc
            continue

        return RoutePlan(
            agent_sequence=seq,
            objective_en=objective_en,
            original_request=original,
            confidence=confidence,
            reason=reason,
            mode="gaia",
            needs_confirmation=(confidence == "low"),
            load_time_s=float(resp.load_time_s or 0.0),
            elapsed_s=resp.elapsed_s,
            tok_per_s=resp.tok_per_s,
            ttft_s=resp.ttft_s,
            first_content_s=resp.first_content_s,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            reasoning_tokens=resp.reasoning_tokens,
            content_tokens=resp.content_tokens,
            reasoning_tokens_estimated=resp.reasoning_tokens_estimated,
            finish_reason=resp.finish_reason,
            reasoning_chars=len(resp.reasoning_text),
        )

    raise ValueError(
        f"GAIA routing failed validation after {max_retries + 1} attempts: {last_error}"
    )