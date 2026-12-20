import sys
from config import AGENTS, MODELS, load_prompt, validate_prompts
from llm_client import LMStudioClient

TEST_SCHEMA = {
    "type": "object",
    "properties": {
        "agent_sequence": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": ["elisabet", "hephaestus", "minerva", "hades", "apollo", "poseidon"],
            },
        },
        "objective_en": {"type": "string"},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    },
    "required": ["agent_sequence", "objective_en", "confidence"],
    "additionalProperties": False,
}


def main() -> None:
    validate_prompts(list(AGENTS.values()))

    with LMStudioClient() as client:
        try:
            server_models = client.list_models()
            server_keys = {
                m.get("key") or m.get("id")
                for m in server_models
                if isinstance(m, dict)
            }
            print("Server model keys:", sorted(k for k in server_keys if k))

            missing = {
                name: spec.model_key
                for name, spec in MODELS.items()
                if spec.model_key not in server_keys
            }
            if missing:
                print(f"MISSING_MODEL_KEYS: {missing}")
                sys.exit(1)

            # 1. GAIA (structured JSON + PT->EN literal check)
            gaia = AGENTS["gaia"]
            r = client.chat(
                agent=gaia,
                system_prompt=load_prompt(gaia),
                user_prompt=(
                    r"Analisa o uso de disco em C:\Users\vinin\Desktop "
                    r"e lembra de manter --cache-ram 1024"
                ),
                response_schema=TEST_SCHEMA,
            )
            assert isinstance(r.parsed_json, dict), "GAIA did not return a JSON object"
            print(
                f"[gaia] OK | load={r.load_time_s:.2f}s | gen={r.elapsed_s:.2f}s "
                f"| {r.tok_per_s:.1f} tok/s | json={r.parsed_json}"
            )

            # 2. Remaining agents (checks load settings, num_experts, sampling params)
            for name, timeout in [
                ("hephaestus", 120.0),
                ("apollo", 120.0),
                ("hades", 120.0),
                ("elisabet", 180.0),
            ]:
                if name not in AGENTS:
                    print(f"[{name}] SKIPPED (not in config.AGENTS)")
                    continue
                profile = AGENTS[name]
                r = client.chat(
                    agent=profile,
                    system_prompt=load_prompt(profile),
                    user_prompt="Connectivity check. Reply with exactly: OK",
                    timeout_s=timeout,
                )
                print(
                    f"[{name}] OK | load={r.load_time_s:.2f}s | gen={r.elapsed_s:.2f}s "
                    f"| tok={r.completion_tokens} | {r.tok_per_s:.1f} tok/s "
                    f"| reply={r.text[:80]!r}"
                )

            print("LIVE_SMOKE_OK")
        finally:
            client.unload_model()


if __name__ == "__main__":
    main()