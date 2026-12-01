# tests/test_cost.py
from pydantic_ai import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from agent import agent
from tests.fakes import (
    FakeGitHubClient,
    FakeRetriever,
    answer,
    make_issue,
    make_settings,
)
from triage import triage_issue


def make_model(name: str, confidence: float, calls: list[str]):
    def respond(messages, info):
        calls.append(name)
        return answer(info, label="question", confidence=confidence,
                      rationale="Asks how to do something.")
    return FunctionModel(respond, model_name=name)


async def test_confident_cheap_answer_skips_the_strong_model(tmp_path):
    calls: list[str] = []
    cheap = make_model("cheap", 0.95, calls)
    strong = make_model("strong", 0.95, calls)
    settings = make_settings(tmp_path, triage_model=cheap, model=strong)
    record = await triage_issue(make_issue(1), github=FakeGitHubClient(),
                                retriever=FakeRetriever(),
                                settings=settings)
    assert calls == ["cheap"]
    assert record.model == "cheap" and record.requests == 1


async def test_unsure_cheap_answer_escalates_to_the_strong_model(tmp_path):
    calls: list[str] = []
    cheap = make_model("cheap", 0.4, calls)
    strong = make_model("strong", 0.9, calls)
    settings = make_settings(tmp_path, triage_model=cheap, model=strong)
    record = await triage_issue(make_issue(1), github=FakeGitHubClient(),
                                retriever=FakeRetriever(),
                                settings=settings)
    assert calls == ["cheap", "strong"]
    assert record.requests == 2  # usage accumulates across both runs
    assert record.decision == "commented"


async def test_a_runaway_run_becomes_an_escalation(tmp_path):
    def loop_forever(messages, info):
        return ModelResponse(parts=[ToolCallPart("list_repo_labels", {})])

    github = FakeGitHubClient()
    with agent.override(model=FunctionModel(loop_forever)):
        record = await triage_issue(make_issue(7), github=github,
                                    retriever=FakeRetriever(),
                                    settings=make_settings(tmp_path))
    assert record.decision == "escalated"
    assert record.reason.startswith("budget:")
    assert github.added_labels == {7: ["needs-triage"]}
    assert github.comments == {}
