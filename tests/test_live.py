"""Checks against real model providers. Skipped by default; they cost a few cents.

ANTHROPIC_API_KEY=... uv run pytest -m live
OPENAI_API_KEY=... EVALWATCH_LIVE_OPENAI_MODEL=<model> uv run pytest -m live
"""

from __future__ import annotations

import os

import pytest

from evalwatch import Groundedness, LLMJudge, Rubric, TestCase
from evalwatch.runner import CaseResult

pytestmark = pytest.mark.live

CASE = TestCase(
    id="return-window",
    input="How long do I have to return something?",
    expected="30 days from delivery",
)
CONTEXT = ("Items can be returned within 30 days of delivery for a full refund.",)
RUBRIC = Rubric("correct", "The output gives the same return window as the reference answer.")


def _models():
    models = []
    if os.environ.get("ANTHROPIC_API_KEY"):
        from evalwatch import AnthropicModel

        model = os.environ.get("EVALWATCH_LIVE_ANTHROPIC_MODEL", "claude-haiku-5-5")
        models.append(AnthropicModel(model))
    if os.environ.get("OPENAI_API_KEY") and os.environ.get("EVALWATCH_LIVE_OPENAI_MODEL"):
        from evalwatch import OpenAIModel

        models.append(OpenAIModel(os.environ["EVALWATCH_LIVE_OPENAI_MODEL"]))
    if not models:
        pytest.skip("no provider key set")
    return models


def test_judge_passes_a_right_answer_and_fails_a_wrong_one():
    for model in _models():
        judge = LLMJudge(RUBRIC, model)
        right = judge(CASE, CaseResult(CASE.id, output="You have 30 days after delivery."))
        wrong = judge(CASE, CaseResult(CASE.id, output="You have 90 days to return it."))
        assert right.passed is True, (model.name, right.reason)
        assert wrong.passed is False, (model.name, wrong.reason)


def test_groundedness_catches_a_contradicted_claim():
    for model in _models():
        g = Groundedness(model)
        answer = "You can return items within 60 days of delivery for a full refund."
        s = g(CASE, CaseResult(CASE.id, output=answer, retrieved_context=CONTEXT))
        assert s.value is not None and s.value < 1, (model.name, s.reason)
        assert s.details["contradicted"] >= 1, (model.name, s.details)
