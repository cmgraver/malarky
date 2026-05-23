from fastapi import Request

from adapters.anthropic import AnthropicAdapter
from adapters.base import BaseAdapter
from adapters.ollama import OllamaAdapter
from config import settings

# Registry of all configured backends. Add a new entry here when adding a backend.
ADAPTERS: dict[str, BaseAdapter] = {
    "ollama": OllamaAdapter(),
    "anthropic": AnthropicAdapter(),
}

# Maps model name prefixes to backend names.
# "anthropic/claude-sonnet-4-20250514" → backend=anthropic, model="claude-sonnet-4-20250514"
_PREFIX_MAP: dict[str, str] = {
    "anthropic/": "anthropic",
    "ollama/": "ollama",
}


def select_backend(request: Request, model: str) -> tuple[BaseAdapter, str]:
    """
    Return (adapter, resolved_model_name).

    Selection priority:
      1. X-Backend header — explicit per-request override
      2. Model name prefix — e.g. "anthropic/claude-sonnet-4-20250514"
      3. DEFAULT_BACKEND env var
    """
    header = request.headers.get("X-Backend")
    if header:
        if header not in ADAPTERS:
            raise ValueError(f"Unknown backend '{header}'. Configured backends: {list(ADAPTERS)}")
        return ADAPTERS[header], model

    for prefix, backend_name in _PREFIX_MAP.items():
        if model.startswith(prefix):
            return ADAPTERS[backend_name], model[len(prefix):]

    default = settings.default_backend
    if default not in ADAPTERS:
        raise ValueError(f"DEFAULT_BACKEND='{default}' is not a configured backend: {list(ADAPTERS)}")
    return ADAPTERS[default], model


def get_all_adapters() -> dict[str, BaseAdapter]:
    return ADAPTERS
