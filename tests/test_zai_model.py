"""Unit tests for ZAI/GLM-5.1 model adapter.

Tests the ZAIModel class with mocked API responses to verify
correct behavior without making real API calls.

Run:
    python3 tests/test_zai_model.py
"""

import json
import sys
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, "/app")

from models.zai_model import ZAIModel


class MockChoice:
    def __init__(self, text):
        self.message = MagicMock(content=text)


class MockUsage:
    def __init__(self, prompt_tokens=10, completion_tokens=5):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens


class MockCompletion:
    def __init__(self, text, prompt_tokens=10, completion_tokens=5):
        self.choices = [MockChoice(text)]
        self.usage = MockUsage(prompt_tokens, completion_tokens)


class TestZAIModel(unittest.TestCase):
    """Test ZAIModel adapter unit tests."""

    def test_init_defaults(self):
        """Test default initialization values."""
        model = ZAIModel(model="glm-5.1", api_key="test-key")
        self.assertEqual(model.model_name, "glm-5.1")
        self.assertEqual(model._api_key, "test-key")
        self.assertIn("z.ai", model._base_url)
        self.assertEqual(model.temperature, 0)
        self.assertIsNone(model._client)

    def test_init_custom_base_url(self):
        """Test custom base URL."""
        model = ZAIModel(
            model="glm-5.1",
            api_key="test-key",
            base_url="https://custom.api/v1",
        )
        self.assertEqual(model._base_url, "https://custom.api/v1")

    def test_init_env_fallback(self):
        """Test API key falls back to ZAI_API_KEY env var."""
        with patch.dict("os.environ", {"ZAI_API_KEY": "env-key"}):
            model = ZAIModel(model="glm-5.1")
            self.assertEqual(model._api_key, "env-key")

    def test_get_model_name(self):
        """Test model name format."""
        model = ZAIModel(model="glm-5.1", api_key="test-key")
        self.assertEqual(model.get_model_name(), "zai/glm-5.1")

    def test_load_model_returns_self(self):
        """Test load_model returns self for lazy init."""
        model = ZAIModel(model="glm-5.1", api_key="test-key")
        result = model.load_model()
        self.assertIs(result, model)

    def test_base_url_trailing_slash_stripped(self):
        """Test trailing slash is removed from base URL."""
        model = ZAIModel(
            model="glm-5.1",
            api_key="test-key",
            base_url="https://api.example.com/v1/",
        )
        self.assertEqual(model._base_url, "https://api.example.com/v1")

    def test_extra_headers(self):
        """Test extra headers are stored."""
        headers = {"X-Custom": "value"}
        model = ZAIModel(
            model="glm-5.1",
            api_key="test-key",
            extra_headers=headers,
        )
        self.assertEqual(model._extra_headers, headers)

    @patch("models.zai_model.ZAIModel._generate")
    def test_generate_calls_async(self, mock_generate):
        """Test synchronous generate delegates to _generate via asyncio."""
        mock_generate.return_value = ("test response", 0.001)
        model = ZAIModel(model="glm-5.1", api_key="test-key")
        result, cost = model.generate("test prompt")

        mock_generate.assert_called_once_with("test prompt", None)
        self.assertEqual(result, "test response")
        self.assertEqual(cost, 0.001)

    def test_generate_with_mocked_client(self):
        """Test _generate with a mocked AsyncOpenAI client."""
        model = ZAIModel(model="glm-5.1", api_key="test-key")
        mock_client = AsyncMock()
        mock_completion = MockCompletion("42", prompt_tokens=5, completion_tokens=1)
        mock_client.chat.completions.create = AsyncMock(return_value=mock_completion)
        model._client = mock_client

        import asyncio
        result, cost = asyncio.run(model._generate("What is 6*7?"))

        self.assertEqual(result, "42")
        self.assertGreater(cost, 0)
        mock_client.chat.completions.create.assert_called_once()

    def test_generate_passes_correct_params(self):
        """Test _generate passes correct model and messages to client."""
        model = ZAIModel(model="glm-5.1", api_key="test-key", temperature=0.5)
        mock_client = AsyncMock()
        mock_completion = MockCompletion("response")
        mock_client.chat.completions.create = AsyncMock(return_value=mock_completion)
        model._client = mock_client

        import asyncio
        asyncio.run(model._generate("test prompt"))

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        self.assertEqual(call_kwargs["model"], "glm-5.1")
        self.assertEqual(call_kwargs["temperature"], 0.5)
        self.assertEqual(call_kwargs["messages"][0]["content"], "test prompt")
        self.assertEqual(call_kwargs["messages"][0]["role"], "user")


if __name__ == "__main__":
    print("── ZAI Model Unit Tests ──\n")
    unittest.main(verbosity=2)
