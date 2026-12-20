from __future__ import annotations

import argparse
from datetime import datetime
import inspect
import time
from pathlib import Path
import subprocess
import sys

from config import AGENTS, MODELS, load_prompt, validate_prompts
from llm_client import LMStudioClient
from orchestrator import (
    AGENT_TIMEOUTS_S,
    DEFAULT_TIMEOUT_S,
    LOGS_DIR,
    build_specialist_prompt,
    verify_server_models,
)

REVIEWER_SYSTEM = (
    "You are performing a candid, text-only prompt engineering review. "
    "Do NOT adopt the persona inside the prompt under review, do NOT emit "
    "<tool_call> blocks, and do NOT rewrite the entire prompt. "
    "If there are no real problems, reply with: OK — no material issues. "
    "Otherwise list at most 5 concrete issues, ordered by impact, using:\n"
    "1. **Issue** — quote the exact phrase causing trouble.\n"
    "   - **Why it breaks/underperforms:** one sentence.\n"
    "   - **Suggested tweak:** one short replacement or added sentence.\n"
    "Keep the entire response concise (under ~350 words)."
)

KNOWN_FAILURES: dict[str, str] = {
    "hephaestus": (
        "Observed failure: in text-only v1 chaining to HADES, HEPHAESTUS appended "
        'an incomplete "Edge Cases Audited" section and called its parse_port() '
        '"strict" even though it lacked isinstance(s, str), ASCII-only digit '
        "validation, and sign/underscore checks."
    ),
    "hades": (
        "Observed failure: (1) on first run HADES emitted a raw <tool_call> despite "
        "a text-only runtime notice; (2) on second run HADES claimed None, 80, and "
        'b"80" were caught by an isinstance guard that did NOT exist in HEPHAESTUS\'s '
        "submitted code (conflating its own proposed rewrite with the original), "
        'contradicted itself on " 80 " vs "80 ", missed "1_000", and emitted '
        '"APPROVED WITH REQUIRED FIXES" instead of strict APPROVED / REJECTED.'
    ),
    "elisabet": (
        "Observed context: ELISABET runs with reasoning.budgetTokens=2048 at ~19 tok/s "
        "inside a 300s timeout; check for instructions that encourage unbounded "
        "planning, verbosity, or missing self-critique of flawed user prompts."
    ),
}


def build_review_prompt(agent_name: str, prompt_text: str, handoff_src: str) -> str:
    parts = [
        f"Review the system prompt for agent `{agent_name}` (v1 text-only orchestrator, "
        "NO shell/file tools, sequential handoffs, local llama.cpp models).",
        "Check for:\n"
        "- Contradictions, vague wording, or dead tool-use rules in text-only mode.\n"
        "- Missing instruction to briefly flag flawed/ambiguous user prompts.\n"
        "- Gaps that let downstream agents trust prior outputs blindly or let upstream "
        "agents emit unverified self-certifications.\n"
        "- Overlap with other agents or instructions that waste reasoning tokens.",
    ]
    if agent_name in KNOWN_FAILURES:
        parts.append(KNOWN_FAILURES[agent_name])

    parts.append(f"=== PROMPT: {agent_name.upper()} ===\n{prompt_text.rstrip()}\n=== END PROMPT ===")

    if agent_name in ("hephaestus", "hades", "elisabet"):
        parts.append(
            "Also note anything weak or missing in orchestrator.py's handoff wrapper below:\n"
            f"```python\n{handoff_src.rstrip()}\n```"
        )
    return "\n\n".join(parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit configured GAIA agent prompts.")
    parser.add_argument(
        "agents",
        nargs="*",
        help="Optional subset of agent names (default: all in config.AGENTS).",
    )
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    args = parse_args()
    targets = [a.lower().lstrip("@") for a in args.agents] if args.agents else list(AGENTS.keys())
    unknown = [a for a in targets if a not in AGENTS]
    if unknown:
        raise ValueError(f"Unknown agent(s): {unknown}. Valid: {list(AGENTS.keys())}")

    validate_prompts([AGENTS[a] for a in targets])
    handoff_src = inspect.getsource(build_specialist_prompt)

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now().astimezone()
    out_path = LOGS_DIR / f"prompt_audit_{now.strftime('%Y-%m-%d_%H%M')}.md"
    out_path.write_text(
        f"# Prompt Audit — {now.isoformat(timespec='seconds')}\n"
        f"Targets: `{targets}`\n\n---\n",
        encoding="utf-8",
        newline="\n",
    )

    needs_cli_unload = False
    with LMStudioClient() as client:
        try:
            verify_server_models(client)
            for name in targets:
                profile = AGENTS[name]
                model_key = MODELS[profile.model_ref].model_key
                timeout_s = AGENT_TIMEOUTS_S.get(name, DEFAULT_TIMEOUT_S)
                prompt_text = load_prompt(profile)
                user_prompt = build_review_prompt(name, prompt_text, handoff_src)

                print(f"\n[AUDIT {name.upper()}] model={model_key} (timeout={timeout_s:.0f}s)...", flush=True)
                t_load = time.perf_counter()
                instance_id = client.load_model(MODELS[profile.model_ref])
                load_s = time.perf_counter() - t_load

                payload = {
                    "model": instance_id,
                    "messages": [
                        {"role": "system", "content": REVIEWER_SYSTEM},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": profile.temperature,
                }
                t_gen = time.perf_counter()
                raw_resp = client.client.post(
                    "/v1/chat/completions", json=payload, timeout=timeout_s
                )
                raw_resp.raise_for_status()
                gen_s = time.perf_counter() - t_gen

                data = raw_resp.json()
                choice = data["choices"][0]
                msg = choice.get("message") or {}
                review_text = (msg.get("content") or "").strip()
                if not review_text:
                    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                    reason = choice.get("finish_reason")
                    review_text = (
                        f"[EMPTY CONTENT | finish_reason={reason} | "
                        f"reasoning_chars={len(reasoning)}]"
                    )
                tok = (data.get("usage") or {}).get("completion_tokens", 0)
                tok_s = (tok / gen_s) if gen_s > 0 else 0.0
                meta = (
                    f"load={load_s:.2f}s | gen={gen_s:.2f}s | "
                    f"tok={tok} | {tok_s:.1f} tok/s"
                )
                print(f"[AUDIT {name.upper()}] {meta}\n{review_text}\n")

                with out_path.open("a", encoding="utf-8", newline="\n") as fh:
                    fh.write(
                        f"\n## {name.upper()} (`{model_key}`)\n"
                        f"*{meta}*\n\n"
                        f"{review_text}\n\n---\n"
                    )
        except Exception:
            needs_cli_unload = True
            raise
        finally:
            unload_target = client.loaded_instance_id or client.loaded_model_key
            try:
                client.unload_model()
                needs_cli_unload = False
            except Exception:
                needs_cli_unload = True
            if needs_cli_unload:
                if unload_target:
                    subprocess.run(["lms", "unload", unload_target], check=False)
                else:
                    print(
                        "[WARN] no tracked LLM identifier to unload; skipping 'lms unload --all' "
                        "to keep any embedding model resident (check `lms ps`)."
                    )

    print(f"Saved report: {out_path}")


if __name__ == "__main__":
    main()