"""DeepEval Service — FastAPI wrapper for containerized LLM evaluation.

Runs inside OrbStack container, exposes REST API for running eval suites,
switching judge models, querying results, and benchmarking across providers.

Endpoints:
    GET  /health              — Container healthcheck
    GET  /config              — Current judge provider info
    PUT  /config/provider     — Switch active judge provider
    GET  /models              — List available providers and models
    POST /eval/run            — Run an eval suite
    GET  /eval/results        — Last N eval results
    GET  /eval/results/{id}   — Specific eval result
    POST /benchmark           — Run same eval across multiple models
"""

import json
import os
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from provider_router import (
    get_judge_model,
    get_provider_info,
    list_available_providers,
    load_config,
)

# ─── App Setup ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="DeepEval Service",
    description="LLM evaluation with provider freedom (OpenRouter, ZAI, Ollama, OpenAI)",
    version="0.1.0",
)

CONFIG_PATH = Path(os.environ.get("DEEPEVAL_CONFIG", "/app/config/deepeval-config.yaml"))
DATA_DIR = Path("/data/evals")
RESULTS_FILE = DATA_DIR / "results.json"

# ─── State ───────────────────────────────────────────────────────────────────

_config_cache = None
_config_mtime = None


RUNTIME_CONFIG = DATA_DIR / "active_provider.json"


def get_config():
    """Load config with file-based caching — reloads if YAML changed.

    Applies runtime override from /data/active_provider.json if present
    (written by PUT /config/provider).
    """
    global _config_cache, _config_mtime
    if CONFIG_PATH.exists():
        mtime = CONFIG_PATH.stat().st_mtime
        if _config_cache is None or mtime != _config_mtime:
            _config_cache = load_config(str(CONFIG_PATH))
            _config_mtime = mtime

    config = _config_cache or {}

    # Apply runtime override if present
    if RUNTIME_CONFIG.exists():
        with open(RUNTIME_CONFIG) as f:
            override = json.load(f)
        config["active_provider"] = override["provider"]
        # Override model if specified
        if override.get("model"):
            providers = config.get("providers", {})
            if override["provider"] in providers:
                providers[override["provider"]]["model"] = override["model"]

    return config


def load_results():
    """Load persisted eval results from JSON file."""
    if RESULTS_FILE.exists():
        with open(RESULTS_FILE) as f:
            return json.load(f)
    return []


def save_results(results):
    """Persist eval results to JSON file."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2, default=str)


# ─── Request/Response Models ────────────────────────────────────────────────

class ProviderSwitchRequest(BaseModel):
    provider: str
    model: str | None = None


class EvalRunRequest(BaseModel):
    suite: str = "vault_agent"
    provider: str | None = None
    model: str | None = None
    arguments: list[str] | None = None


class BenchmarkRequest(BaseModel):
    suite: str = "vault_agent"
    providers: list[dict] | None = None
    """Each dict: {"provider": "openrouter", "model": "anthropic/claude-sonnet-4"}"""


# ─── Endpoints ───────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    """Container healthcheck — returns 200 if service is alive."""
    config = get_config()
    provider_info = get_provider_info(config)
    return {
        "status": "ok",
        "service": "deepeval",
        "active_provider": provider_info["provider"],
        "active_model": provider_info["model"],
        "config_loaded": bool(config),
    }


@app.get("/config")
async def show_config():
    """Show current judge provider configuration."""
    config = get_config()
    provider_info = get_provider_info(config)
    available = list_available_providers(config)
    defaults = config.get("defaults", {})
    suites = config.get("test_suites", {})

    return {
        "active_provider": provider_info,
        "available_providers": available,
        "defaults": defaults,
        "test_suites": {k: v["description"] for k, v in suites.items()},
    }


@app.put("/config/provider")
async def switch_provider(req: ProviderSwitchRequest):
    """Switch the active judge provider at runtime.

    Persists the override to /data/active_provider.json (writable volume).
    The override survives container restarts. Edit deepeval-config.yaml
    directly to make permanent config changes.
    """
    config = get_config()
    providers = config.get("providers", {})

    if req.provider not in providers:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown provider '{req.provider}'. "
                   f"Available: {list(providers.keys())}",
        )

    # Write runtime override to persistent volume
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    override = {"provider": req.provider}
    if req.model:
        override["model"] = req.model
    with open(RUNTIME_CONFIG, "w") as f:
        json.dump(override, f)

    # Invalidate cache so next get_config() picks up override
    global _config_cache, _config_mtime
    _config_cache = None
    _config_mtime = None

    new_config = get_config()
    info = get_provider_info(new_config)

    return {
        "status": "switched",
        "active_provider": info["provider"],
        "active_model": info["model"],
    }


@app.get("/models")
async def list_models():
    """List all configured providers and their models."""
    config = get_config()
    return {"providers": list_available_providers(config)}


@app.post("/eval/run")
async def run_eval(req: EvalRunRequest):
    """Run a named eval suite using the active (or specified) judge model.

    Executes deepeval CLI inside the container and captures results.
    """
    config = get_config()

    # Resolve test suite path
    suites = config.get("test_suites", {})
    if req.suite not in suites:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown suite '{req.suite}'. "
                   f"Available: {list(suites.keys())}",
        )

    test_path = suites[req.suite]["path"]
    eval_id = str(uuid.uuid4())[:8]
    timestamp = datetime.now(timezone.utc).isoformat()

    # Build deepeval CLI command
    cmd = ["deepeval", "test", "run", test_path]

    # If provider specified, set env vars for this run
    env_extra = {}
    if req.provider:
        providers = config.get("providers", {})
        if req.provider not in providers:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown provider '{req.provider}'",
            )
        pc = providers[req.provider]
        env_extra["OPENROUTER_API_KEY"] = pc.get("api_key", "")
        if req.provider == "openrouter":
            # DeepEval reads these env vars for OpenRouterModel defaults
            existing_env = dict(__import__("os").environ)
            existing_env.update({
                "OPENROUTER_MODEL_NAME": req.model or pc.get("model", ""),
                "OPENROUTER_API_KEY": pc.get("api_key", ""),
            })

    if req.arguments:
        cmd.extend(req.arguments)

    # Run the eval
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,
            cwd="/app",
        )
        success = result.returncode == 0
        output = result.stdout[-2000:] if result.stdout else ""
        errors = result.stderr[-1000:] if result.stderr else ""
    except subprocess.TimeoutExpired:
        success = False
        output = ""
        errors = "Eval timed out after 300 seconds"
    except Exception as e:
        success = False
        output = ""
        errors = str(e)

    # Persist result
    eval_result = {
        "id": eval_id,
        "timestamp": timestamp,
        "suite": req.suite,
        "test_path": test_path,
        "provider": req.provider or config.get("active_provider", "unknown"),
        "model": req.model or get_provider_info(config).get("model", "unknown"),
        "success": success,
        "output": output,
        "errors": errors,
    }

    results = load_results()
    results.append(eval_result)
    save_results(results)

    return eval_result


@app.get("/eval/results")
async def get_results(limit: int = 10):
    """Get last N eval results."""
    results = load_results()
    return {
        "count": len(results),
        "results": results[-limit:],
    }


@app.get("/eval/results/{eval_id}")
async def get_result(eval_id: str):
    """Get a specific eval result by ID."""
    results = load_results()
    for r in results:
        if r["id"] == eval_id:
            return r
    raise HTTPException(status_code=404, detail=f"Result {eval_id} not found")


@app.post("/benchmark")
async def benchmark(req: BenchmarkRequest):
    """Run the same eval suite across multiple models for comparison.

    Each provider config is used sequentially. Results are collected
    and returned in a comparison table format.
    """
    config = get_config()
    suites = config.get("test_suites", {})

    if req.suite not in suites:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown suite '{req.suite}'. "
                   f"Available: {list(suites.keys())}",
        )

    # Default: benchmark all configured providers
    targets = req.providers
    if not targets:
        providers = config.get("providers", {})
        targets = [
            {"provider": name, "model": pc.get("model", "unknown")}
            for name, pc in providers.items()
            if pc.get("api_key")  # only providers with keys configured
        ]

    if len(targets) < 2:
        raise HTTPException(
            status_code=400,
            detail="Need at least 2 providers for benchmarking",
        )

    # Run eval with each provider
    comparison = []
    for target in targets:
        eval_req = EvalRunRequest(
            suite=req.suite,
            provider=target["provider"],
            model=target.get("model"),
        )
        result = await run_eval(eval_req)
        comparison.append({
            "provider": target["provider"],
            "model": target.get("model", "unknown"),
            "success": result["success"],
            "eval_id": result["id"],
        })

    return {
        "suite": req.suite,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "comparison": comparison,
    }


# ─── Startup Event ──────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup():
    print(f"DeepEval Service starting...", flush=True)
    print(f"Config path: {CONFIG_PATH}", flush=True)
    config = get_config()
    info = get_provider_info(config)
    print(f"Active judge: {info['provider']}/{info['model']}", flush=True)
    print(f"Ready on port 8900", flush=True)
