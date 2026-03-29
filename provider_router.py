"""Provider router — config-driven DeepEval model resolver.

Reads deepeval-config.yaml and returns the configured judge model.
Each provider maps to a DeepEval model instance (OpenRouterModel,
ZAIModel, etc.) so test files stay provider-agnostic.

Usage:
    from provider_router import get_judge_model, load_config

    config = load_config("/app/config/deepeval-config.yaml")
    judge = get_judge_model(config)
    result, cost = judge.generate("Is this answer correct?")
"""

import os
import re

import yaml

from deepeval.models import OpenRouterModel, LiteLLMModel
from models.zai_model import ZAIModel


def load_config(config_path):
    """Load and resolve deepeval-config.yaml.

    Resolves ${ENV_VAR} references in string values to actual
    environment variables. Returns the parsed config dict.
    """
    with open(config_path) as f:
        raw = f.read()

    # Resolve ${VAR_NAME} placeholders from environment
    def _env_replacer(match):
        var = match.group(1)
        value = os.environ.get(var, "")
        return value

    resolved = re.sub(r"\$\{(\w+)\}", _env_replacer, raw)
    config = yaml.safe_load(resolved)
    return config


def get_judge_model(config):
    """Return a DeepEval model instance for the active provider.

    Args:
        config: Parsed deepeval-config.yaml dict.

    Returns:
        A DeepEval model instance with generate(prompt) -> (text, cost).
    """
    provider_name = config.get("active_provider", "openrouter")
    providers = config.get("providers", {})
    pc = providers.get(provider_name, {})

    if provider_name == "openrouter":
        return OpenRouterModel(
            model=pc.get("model"),
            api_key=pc.get("api_key"),
            temperature=pc.get("temperature", 0),
            cost_per_input_token=pc.get("cost_per_input_token"),
            cost_per_output_token=pc.get("cost_per_output_token"),
        )

    if provider_name == "zai":
        return ZAIModel(
            model=pc.get("model", "glm-5.1"),
            api_key=pc.get("api_key"),
            base_url=pc.get("base_url", "https://api.z.ai/api/coding/paas/v4"),
            temperature=pc.get("temperature", 0),
            extra_headers=pc.get("extra_headers"),
        )

    if provider_name == "openai":
        return LiteLLMModel(
            model=pc.get("model", "gpt-4.1"),
            api_key=pc.get("api_key"),
            temperature=pc.get("temperature", 0),
        )

    if provider_name == "ollama":
        return LiteLLMModel(
            model=f"ollama/{pc.get('model', 'deepseek-r1:8b')}",
            api_key=pc.get("api_key", "ollama"),
            base_url=pc.get("base_url", "http://host.docker.internal:11434/v1"),
            temperature=pc.get("temperature", 0),
        )

    raise ValueError(
        f"Unknown provider: {provider_name}. "
        f"Supported: openrouter, zai, openai, ollama"
    )


def get_provider_info(config):
    """Return human-readable info about the active provider."""
    provider_name = config.get("active_provider", "unknown")
    providers = config.get("providers", {})
    pc = providers.get(provider_name, {})

    return {
        "provider": provider_name,
        "model": pc.get("model", "unknown"),
        "base_url": pc.get("base_url", ""),
        "temperature": pc.get("temperature", 0),
        "has_api_key": bool(pc.get("api_key")),
    }


def list_available_providers(config):
    """Return all configured providers with their models."""
    providers = config.get("providers", {})
    result = {}
    for name, pc in providers.items():
        result[name] = {
            "model": pc.get("model", "unknown"),
            "has_api_key": bool(pc.get("api_key")),
        }
    return result
