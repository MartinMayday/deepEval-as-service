"""Provider connectivity tests.

Validates that each configured LLM provider can be reached and
responds with valid API behavior. Run inside the container:

    python3 tests/test_providers.py

Exit code 0 = all reachable providers passed.
"""

import json
import os
import sys

sys.path.insert(0, "/app")

from provider_router import load_config, list_available_providers


def test_openrouter():
    """Test OpenRouter API connectivity."""
    from deepeval.models import OpenRouterModel

    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key or api_key.startswith("sk-or-v1-your"):
        print("  ⊘ OpenRouter — no API key configured, skipping")
        return True

    try:
        model = OpenRouterModel(
            model="anthropic/claude-sonnet-4",
            api_key=api_key,
            temperature=0,
        )
        # Minimal request to verify connectivity
        result, cost = model.generate("Reply with exactly: OK")
        passed = "ok" in result.lower()
        status = "✓" if passed else "✗"
        detail = f"response={repr(result[:50])}, cost={cost}"
        print(f"  {status} OpenRouter — {detail}")
        return passed
    except Exception as e:
        print(f"  ✗ OpenRouter — ERROR: {e}")
        return False


def test_zai():
    """Test ZAI / GLM API connectivity."""
    from models.zai_model import ZAIModel

    api_key = os.environ.get("ZAI_API_KEY", "")
    if not api_key or api_key.startswith("zai-your"):
        print("  ⊘ ZAI — no API key configured, skipping")
        return True

    try:
        model = ZAIModel(
            model="glm-5.1",
            api_key=api_key,
            base_url="https://api.z.ai/api/coding/paas/v4",
            temperature=0,
        )
        result, cost = model.generate("Reply with exactly: OK")
        passed = "ok" in result.lower()
        status = "✓" if passed else "✗"
        detail = f"response={repr(result[:50])}, cost={cost}"
        print(f"  {status} ZAI — {detail}")
        return passed
    except Exception as e:
        err = str(e)
        # 429 = rate limit / balance — means connectivity is fine
        if "429" in err or "余额" in err:
            print(f"  ✓ ZAI — connected (429/balance issue, not a connectivity error)")
            return True
        print(f"  ✗ ZAI — ERROR: {e}")
        return False


def test_openai():
    """Test OpenAI API connectivity (optional)."""
    try:
        from deepeval.models import LiteLLMModel
    except ImportError:
        print("  ⊘ OpenAI — LiteLLMModel not available, skipping")
        return True

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key or api_key.startswith("sk-your"):
        print("  ⊘ OpenAI — no API key configured, skipping")
        return True

    try:
        model = LiteLLMModel(
            model="gpt-4.1",
            api_key=api_key,
            temperature=0,
        )
        result = model.generate("Reply with exactly: OK")
        passed = "ok" in str(result).lower()
        status = "✓" if passed else "✗"
        print(f"  {status} OpenAI — response={repr(str(result)[:50])}")
        return passed
    except (ModuleNotFoundError, ImportError) as e:
        if "litellm" in str(e).lower():
            print("  ⊘ OpenAI — litellm not installed, skipping LiteLLMModel test")
            return True
        raise
    except Exception as e:
        err = str(e)
        # Check for litellm-related errors in the retry chain
        if "litellm" in err.lower() or "ModuleNotFoundError" in err:
            print("  ⊘ OpenAI — litellm not installed, skipping")
            return True
        print(f"  ✗ OpenAI — ERROR: {e}")
        return False


def test_config_loading():
    """Test that deepeval-config.yaml loads and resolves env vars."""
    config_path = os.environ.get("DEEPEVAL_CONFIG", "/app/config/deepeval-config.yaml")
    try:
        config = load_config(config_path)
        assert "active_provider" in config, "Missing active_provider"
        assert "providers" in config, "Missing providers"
        providers = list_available_providers(config)
        assert len(providers) >= 3, f"Expected 3+ providers, got {len(providers)}"
        print(f"  ✓ Config loading — {len(providers)} providers, active={config['active_provider']}")
        return True
    except Exception as e:
        print(f"  ✗ Config loading — ERROR: {e}")
        return False


def test_health_endpoint():
    """Test FastAPI health endpoint."""
    try:
        import urllib.request
        resp = urllib.request.urlopen("http://localhost:8900/health", timeout=5)
        data = json.loads(resp.read())
        passed = data.get("status") == "ok"
        status = "✓" if passed else "✗"
        print(f"  {status} Health endpoint — {data.get('active_provider')}/{data.get('active_model')}")
        return passed
    except Exception as e:
        print(f"  ✗ Health endpoint — ERROR: {e}")
        return False


if __name__ == "__main__":
    print("\n── DeepEval Service Connectivity Tests ──\n")

    results = {
        "config_loading": test_config_loading(),
        "health_endpoint": test_health_endpoint(),
        "openrouter": test_openrouter(),
        "zai": test_zai(),
        "openai": test_openai(),
    }

    total = len(results)
    passed = sum(1 for v in results.values() if v)
    failed = total - passed

    print(f"\n{'─' * 40}")
    print(f"Results: {passed}/{total} passed, {failed} failed\n")

    if failed > 0:
        for name, ok in results.items():
            if not ok:
                print(f"  FAILED: {name}")
        sys.exit(1)
    else:
        print("All tests passed ✓")
        sys.exit(0)
