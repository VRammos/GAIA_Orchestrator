from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    model_key: str
    context_length: int
    flash_attention: bool = True
    offload_kv_cache_to_gpu: bool = True
    num_experts: int | None = None


@dataclass(frozen=True)
class AgentProfile:
    name: str
    model_ref: str
    prompt_file: str
    temperature: float
    expects_json: bool = False
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    repeat_penalty: float | None = None


LM_STUDIO_BASE_URL = "http://localhost:1235"
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
REQUEST_TIMEOUT_S = 120.0
MAX_RETRIES = 2


MODELS: dict[str, ModelSpec] = {
    "gaia": ModelSpec(
        model_key="qwen3.5-4b-uncensored-hauhaucs-aggressive",
        context_length=8192,
        flash_attention=True,
        offload_kv_cache_to_gpu=True,
        num_experts=None,
    ),
    "hephaestus": ModelSpec(
        model_key="devstral-small-2-24b-instruct-2512",
        context_length=16384,
        flash_attention=True,
        offload_kv_cache_to_gpu=True,
        num_experts=None,
    ),
    "apollo": ModelSpec(
        model_key="gemma4-12b-qat-uncensored-hauhaucs-balanced",
        context_length=16384,
        flash_attention=True,
        offload_kv_cache_to_gpu=True,
        num_experts=None,
    ),
    "hades": ModelSpec(
        model_key="cyber-tiel-coder-35b-a3b",
        context_length=24576,
        flash_attention=True,
        offload_kv_cache_to_gpu=True,
        num_experts=8,
    ),
    "elisabet": ModelSpec(
        model_key="qwen3.8-27b-heretic-abliterated-uncensored",
        context_length=24576,
        flash_attention=True,
        offload_kv_cache_to_gpu=True,
        num_experts=None,
    ),
}


AGENTS: dict[str, AgentProfile] = {
    "gaia": AgentProfile(
        name="gaia",
        model_ref="gaia",
        prompt_file="gaia_router.txt",
        temperature=0.1,
        expects_json=True,
        top_p=None,
        top_k=None,
        min_p=None,
        repeat_penalty=None,
    ),
    "elisabet": AgentProfile(
        name="elisabet",
        model_ref="elisabet",
        prompt_file="elisabet_spec.txt",
        temperature=1.0,
        expects_json=False,
        top_p=0.95,
        top_k=20,
        min_p=None,
        repeat_penalty=None,
    ),
    "poseidon": AgentProfile(
        name="poseidon",
        model_ref="gaia",
        prompt_file="poseidon_storage.txt",
        temperature=0.15,
        expects_json=False,
        top_p=None,
        top_k=None,
        min_p=None,
        repeat_penalty=None,
    ),
    "hephaestus": AgentProfile(
        name="hephaestus",
        model_ref="hephaestus",
        prompt_file="hephaestus_code.txt",
        temperature=0.15,
        expects_json=False,
        top_p=None,
        top_k=None,
        min_p=None,
        repeat_penalty=None,
    ),
    "minerva": AgentProfile(
        name="minerva",
        model_ref="hephaestus",
        prompt_file="minerva_re.txt",
        temperature=0.15,
        expects_json=False,
        top_p=None,
        top_k=None,
        min_p=None,
        repeat_penalty=None,
    ),
    "hades": AgentProfile(
        name="hades",
        model_ref="hades",
        prompt_file="hades_security.txt",
        temperature=0.2,
        expects_json=False,
        top_p=None,
        top_k=None,
        min_p=None,
        repeat_penalty=None,
    ),
    "apollo": AgentProfile(
        name="apollo",
        model_ref="apollo",
        prompt_file="apollo_tutor.txt",
        temperature=0.6,
        expects_json=False,
        top_p=0.9,
        top_k=64,
        min_p=0.05,
        repeat_penalty=1.1,
    ),
}


def load_prompt(profile: AgentProfile) -> str:
    path = PROMPTS_DIR / profile.prompt_file
    text = path.read_text(encoding="utf-8")
    stripped = text.strip()
    if not stripped:
        raise ValueError(f"Prompt file {path} is empty or contains only whitespace")
    return stripped


def validate_prompts(profiles: list[AgentProfile]) -> None:
    for profile in profiles:
        try:
            load_prompt(profile)
        except FileNotFoundError as e:
            raise RuntimeError(f"Missing prompt file for agent {profile.name}: {e}") from e
        except ValueError as e:
            raise RuntimeError(f"Invalid prompt file for agent {profile.name}: {e}") from e
