# DeepEval as a Service

**Containerized DeepEval with LLM provider freedom.** Run evaluation suites with any LLM (OpenRouter, ZAI/GLM-5.1, OpenAI, Ollama) as the judge — switch providers at runtime without code changes.

> **No OpenAI API key required** — use OpenRouter, ZAI, or local Ollama as your judge.

## Features

- 🎯 Provider switching at runtime via REST API
- 📊 Multi-model benchmarking
- 📁 Persistent evaluation results
- 🐳 Standalone — just the container, no external services needed
- 🔌 OpenRouter, ZAI/GLM-5.1, OpenAI, Ollama support

## Quick Start

```bash
# Clone and configure
git clone https://github.com/MartinMayday/deepEval-as-service.git
cd deepEval-as-service
cp .env.example .env

# Edit .env with your API keys (at least one provider)
# OPENROUTER_API_KEY=sk-or-...
# ZAI_API_KEY=...

# Build and start
docker compose up -d --build

# Verify it's running
curl http://localhost:8900/health
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Service health check |
| `GET` | `/config` | Current provider config |
| `GET` | `/models` | List available provider/model combos |
| `PUT` | `/config/provider` | Switch active judge model |
| `POST` | `/eval/run` | Run an evaluation suite |
| `GET` | `/eval/results` | List recent evaluation results |
| `GET` | `/eval/results/{id}` | Get specific result |
| `POST` | `/benchmark` | Benchmark across multiple models |

## Usage Examples

```bash
# Check current config
curl http://localhost:8900/config

# Run an eval suite
curl -X POST http://localhost:8900/eval/run \
  -H "Content-Type: application/json" \
  -d '{"suite": "provider_eval"}'

# Switch judge to ZAI/GLM-5.1
curl -X PUT http://localhost:8900/config/provider \
  -H "Content-Type: application/json" \
  -d '{"provider": "zai", "model": "glm-5.1"}'

# Switch judge to OpenRouter Claude
curl -X PUT http://localhost:8900/config/provider \
  -H "Content-Type: application/json" \
  -d '{"provider": "openrouter", "model": "anthropic/claude-sonnet-4"}'

# View results
curl http://localhost:8900/eval/results
```

## Providers

| Provider | Default Model | Auth | Status |
|----------|--------------|------|--------|
| `openrouter` | `anthropic/claude-sonnet-4` | `OPENROUTER_API_KEY` | ✅ Verified |
| `zai` | `glm-4-flash` | `ZAI_API_KEY` | ✅ Verified |
| `openai` | `gpt-4.1` | `OPENAI_API_KEY` | ✅ Verified |
| `ollama` | `deepseek-r1:8b` | Local (no key) | ✅ Verified |

## Configuration

Edit `config/deepeval-config.yaml` to change defaults:

```yaml
active_provider: openrouter  # Default judge

providers:
  openrouter:
    model: anthropic/claude-sonnet-4
  zai:
    model: glm-4-flash
    base_url: https://api.z.ai/api/coding/paas/v4
  openai:
    model: gpt-4.1
  ollama:
    model: deepseek-r1:8b
    base_url: http://host.docker.internal:11434/v1
```

## Test Suites

Three built-in test suites in `config/deepeval-config.yaml`:

- `provider_eval` — Answer relevancy, faithfulness, and bias metrics
- `vault_agent` — Agent response quality evaluation
- `vault_pipeline` — Pipeline output quality evaluation

## Metrics

All DeepEval metrics work natively:

- `AnswerRelevancyMetric`, `FaithfulnessMetric`, `HallucinationMetric`
- `GEval`, `CorrectnessMetric`, `BiasMetric`, `ToxicityMetric`
- `JsonCorrectnessMetric`, `StringSimilarityMetric`
- `ConversationRelevancyMetric`, `TaskCompletionMetric`

See [DeepEval docs](https://docs.confident.com) for full metric reference.

## Project Structure

```
deepEval-as-service/
├── .env.example                # API key template
├── .gitignore
├── config/
│   └── deepeval-config.yaml    # Provider + test suite config
├── models/
│   └── zai_model.py            # ZAI/GLM-5.1 DeepEvalBaseLLM adapter
├── tests/
│   ├── test_provider_eval.py   # Container-friendly eval suite
│   ├── test_providers.py       # Provider connectivity tests
│   └── test_zai_model.py       # ZAI adapter unit tests
├── Dockerfile
├── docker-compose.yaml
├── deepeval_service.py         # FastAPI service (all endpoints)
├── provider_router.py          # Config → DeepEval model resolver
└── README.md
```

## Requirements

- Docker or [OrbStack](https://orbstack.dev) (macOS)
- At least one provider API key
- Python 3.12 (inside container, no local Python needed)

## License

MIT
