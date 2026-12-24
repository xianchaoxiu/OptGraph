"""Read local settings without exporting file credentials to child processes."""

import os
from pathlib import Path

from dotenv import dotenv_values


LOCAL_ENV_PATH = Path(__file__).resolve().with_name(".env")
_FILE_SETTINGS = dotenv_values(LOCAL_ENV_PATH, interpolate=False)


def get_setting(name: str, default: str = "") -> str:
    if name in os.environ:
        return os.environ[name]
    value = _FILE_SETTINGS.get(name)
    return default if value is None else value


def openai_base_url() -> str:
    return get_setting("OPENAI_BASE_URL").strip() or get_setting("OPENAI_API_BASE").strip() or "https://api.openai.com/v1"


def require_api_key(name: str) -> str:
    key = get_setting(name).strip()
    if not key:
        raise ValueError(f"Missing {name}. Set it in the local .env file or environment.")
    return key


def solver_environment() -> dict[str, str]:
    return {
        name: value
        for name, value in os.environ.items()
        if not name.upper().endswith("_API_KEY")
    }


def enabled(name: str, default: bool) -> bool:
    """Boolean setting; an empty value means the default."""
    value = get_setting(name).strip().lower()
    return default if not value else value not in {"0", "false", "no", "off"}


# Provider by model-name prefix, so that a newer model of a known family needs no code change.
PROVIDER_PREFIXES = {
    "gpt-": "openai", "o1": "openai", "o3": "openai", "o4": "openai",
    "deepseek": "deepseek", "minimax": "minimax", "gemini": "gemini",
}


def infer_provider_from_model(model_name: str) -> str:
    for prefix, provider in PROVIDER_PREFIXES.items():
        if model_name.lower().startswith(prefix):
            return provider
    raise ValueError(
        f"No provider is known for model {model_name}. Set OPTGRAPH_MODELING_PROVIDER, "
        "OPTGRAPH_CODING_PROVIDER, or OPTGRAPH_JUDGE_PROVIDER."
    )
