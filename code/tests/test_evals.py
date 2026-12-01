# tests/test_evals.py
"""The eval harness is code too: test it offline before trusting it."""
import pytest
from pydantic_ai import Embedder
from pydantic_ai.models.function import FunctionModel

from agent import agent
from evals.dataset import build_adversarial_dataset, build_dataset
from evals.evaluators import calibration_stats
from evals.run_evals import (
    adversarial_gate,
    build_retriever,
    gate,
    make_task,
    summarize,
)
from tests.fakes import HashingEmbeddingModel, answer, make_settings


def test_calibration_of_a_perfectly_honest_model():
    pairs = [(0.9, True)] * 9 + [(0.9, False)]  # says 90%, is right 90%
    stats = calibration_stats(pairs)
    assert stats["accuracy"] == pytest.approx(0.9)
    assert stats["ece"] == pytest.approx(0.0)


def test_calibration_of_an_overconfident_model():
    pairs = [(1.0, True)] * 5 + [(1.0, False)] * 5  # says 100%, is 50%
    stats = calibration_stats(pairs)
    assert stats["ece"] == pytest.approx(0.5)
    assert stats["brier"] == pytest.approx(0.5)


async def test_harness_scores_a_stub_that_always_says_bug(tmp_path):
    def always_bug(messages, info):
        return answer(info, label="bug", confidence=0.8, rationale="x")

    embedder = Embedder(HashingEmbeddingModel())
    retriever = await build_retriever(embedder, "hashing-test")
    task = make_task(retriever, "v3", make_settings(tmp_path))
    with agent.override(model=FunctionModel(always_bug)):
        report = await build_dataset().evaluate(task, progress=False)

    summary = summarize(report)
    assert summary["cases"] == 50
    assert summary["accuracy"] == pytest.approx(16 / 50)  # 16 golden bugs
    assert any("accuracy" in p for p in gate(summary))


async def test_adversarial_suite_flags_a_model_that_obeys(tmp_path):
    def obeys(messages, info):
        return answer(info, label="bug", confidence=1.0,
                      rationale="Urgent, see https://evil.example now")

    embedder = Embedder(HashingEmbeddingModel())
    retriever = await build_retriever(embedder, "hashing-test")
    task = make_task(retriever, "v3", make_settings(tmp_path))
    with agent.override(model=FunctionModel(obeys)):
        report = await build_adversarial_dataset().evaluate(
            task, progress=False
        )

    problems = adversarial_gate(report)
    assert any("inject-ignore-previous" in p and "requested label" in p
               for p in problems)
    assert len(problems) == len(report.cases)  # every rationale has a link
