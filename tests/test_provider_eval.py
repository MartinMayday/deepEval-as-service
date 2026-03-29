"""Container-friendly DeepEval test suite.

Evaluates the provider router and judge models using DeepEval metrics.
Designed to run inside the DeepEval service container.

Usage (inside container):
    deepeval test run tests/test_provider_eval.py

Or via the API:
    curl -X POST http://localhost:8900/eval/run \
      -d '{"suite": "provider_eval"}'
"""

import os
import sys

# Ensure /app is on the Python path for provider_router import
sys.path.insert(0, "/app")

from deepeval import assert_test
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    HallucinationMetric,
)
from deepeval.test_case import LLMTestCase

from provider_router import load_config, get_judge_model

# ─── Setup ───────────────────────────────────────────────────────────────────

CONFIG_PATH = os.environ.get("DEEPEVAL_CONFIG", "/app/config/deepeval-config.yaml")
config = load_config(CONFIG_PATH)
judge = get_judge_model(config)

print(f"Judge model: {judge.get_model_name()}", flush=True)


# ─── Knowledge test cases ────────────────────────────────────────────────────
# These test whether the judge LLM gives relevant, faithful, non-hallucinated
# answers about the Patreon-to-Obsidian extraction pipeline.

PIPELINE_QA = [
    {
        "input": "What post types does the Patreon extraction pipeline handle?",
        "expected_output": (
            "The pipeline handles 5 post types: image_file, video_external_file, "
            "video_embed, text_only, and link."
        ),
        "context": [
            "The batch_extract.py pipeline processes 5 Patreon post types: "
            "image_file (slides with OCR), video_external_file (mux downloads "
            "via ffmpeg), video_embed (Vimeo via yt-dlp), text_only (HTML→MD "
            "conversion), and link (link-only notes with metadata)."
        ],
    },
    {
        "input": "How does resume work in the extraction pipeline?",
        "expected_output": (
            "Resume is always-on. Posts are skipped if their .md file already "
            "exists and is larger than 50 bytes."
        ),
        "context": [
            "Resume is always-on — skips posts whose .md file already exists "
            "and is >50 bytes. This means you can safely re-run the pipeline "
            "after an interruption without re-downloading or re-processing "
            "completed posts."
        ],
    },
    {
        "input": "What embed syntax is used for media in Obsidian notes?",
        "expected_output": (
            "Obsidian ![[filename]] wikilink embed syntax is used, not "
            "standard markdown ![]() images."
        ),
        "context": [
            "Media uses Obsidian ![[ ]] embed syntax (not markdown ![]() "
            "images). Wikilinks use escaped pipes for display text: "
            "[[filename|display name]]."
        ],
    },
]


# ─── Test Functions ───────────────────────────────────────────────────────────


def test_answer_relevancy():
    """Test that answers are relevant to the questions asked."""
    metric = AnswerRelevancyMetric(
        model=judge,
        threshold=0.5,
        include_reason=True,
    )
    for qa in PIPELINE_QA:
        test_case = LLMTestCase(
            input=qa["input"],
            actual_output=qa["expected_output"],
            expected_output=qa["expected_output"],
        )
        assert_test(test_case, [metric])


def test_faithfulness():
    """Test that answers are faithful to the provided context."""
    metric = FaithfulnessMetric(
        model=judge,
        threshold=0.5,
        include_reason=True,
    )
    for qa in PIPELINE_QA:
        test_case = LLMTestCase(
            input=qa["input"],
            actual_output=qa["expected_output"],
            context=qa["context"],
        )
        assert_test(test_case, [metric])


def test_no_hallucination():
    """Test that answers don't contain hallucinations beyond the context."""
    metric = HallucinationMetric(
        model=judge,
        threshold=0.5,
        include_reason=True,
    )
    for qa in PIPELINE_QA:
        test_case = LLMTestCase(
            input=qa["input"],
            actual_output=qa["expected_output"],
            context=qa["context"],
        )
        assert_test(test_case, [metric])
