"""ZAI/GLM-5.1 provider adapter for DeepEval.

OpenAI-compatible adapter using the official openai Python client.
ZAI's API follows the OpenAI chat completions format, so we reuse
the same AsyncOpenAI client pattern that OpenRouterModel uses internally.
"""

import os
from typing import Dict, Optional, Tuple, Union

from deepeval.models import DeepEvalBaseLLM
from openai import AsyncOpenAI


class ZAIModel(DeepEvalBaseLLM):
    """ZAI GLM-5.1 adapter — OpenAI-compatible endpoint.

    Usage:
        model = ZAIModel(
            model="glm-5.1",
            api_key="zai-...",
            base_url="https://api.z.ai/api/coding/paas/v4",
        )
        result, cost = model.generate("What is 2+2?")
    """

    def __init__(self, model, api_key=None, base_url=None, temperature=0,
                 extra_headers=None):
        self.model_name = model or "glm-5.1"
        self._api_key = api_key or os.environ.get("ZAI_API_KEY")
        self._base_url = (base_url or "https://api.z.ai/api/coding/paas/v4").rstrip("/")
        self.temperature = temperature
        self._extra_headers = extra_headers or {}
        self._client = None

    def load_model(self, *args, **kwargs):
        """Return self — client is created lazily."""
        return self

    def _get_client(self):
        """Lazy-init AsyncOpenAI client with ZAI config."""
        if self._client is None:
            default_headers = {"X-Provider": "zai"}
            default_headers.update(self._extra_headers)
            self._client = AsyncOpenAI(
                api_key=self._api_key,
                base_url=self._base_url,
                default_headers=default_headers,
            )
        return self._client

    def generate(self, prompt, schema=None):
        """Synchronous generate — runs the async version in an event loop."""
        from deepeval.models.llms.utils import safe_asyncio_run
        return safe_asyncio_run(
            self._generate(prompt, schema)
        )

    async def a_generate(self, prompt, schema=None):
        """Async generate — returns (output, cost) tuple."""
        return await self._generate(prompt, schema)

    async def _generate(self, prompt, schema=None):
        """Core generation logic using AsyncOpenAI client."""
        client = self._get_client()

        kwargs = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
        }

        if schema is not None:
            # Try structured output if the provider supports it
            try:
                kwargs["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema.__name__ if hasattr(schema, "__name__") else "output",
                        "schema": schema.model_json_schema(),
                    }
                }
            except Exception:
                pass  # Fall back to plain text + JSON parsing

        completion = await client.chat.completions.create(**kwargs)

        output = completion.choices[0].message.content

        # Estimate cost — ZAI pricing unknown, return 0.0
        cost = 0.0
        if completion.usage:
            # Rough estimate based on typical pricing
            cost = (completion.usage.prompt_tokens * 0.000001 +
                    completion.usage.completion_tokens * 0.000002)

        if schema is not None and isinstance(output, str):
            try:
                import json
                from deepeval.utils import trim_and_load_json
                json_output = trim_and_load_json(output)
                return schema.model_validate(json_output), cost
            except Exception:
                pass

        return output, cost

    def get_model_name(self):
        return f"zai/{self.model_name}"
