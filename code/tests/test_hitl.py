# tests/test_hitl.py
from pydantic_ai import ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel

import approvals
from agent import agent
from review import resume
from tests.fakes import (
    FakeGitHubClient,
    FakeRetriever,
    answer,
    make_issue,
    make_settings,
)
from triage import triage_issue


def classify_with(confidence):
    def respond(messages, info):
        return answer(info, label="bug", confidence=confidence,
                      rationale="Crash.")
    return FunctionModel(respond)


async def run(issue, settings, model, github=None):
    github = github or FakeGitHubClient()
    with agent.override(model=model):
        record = await triage_issue(issue, github=github,
                                    retriever=FakeRetriever(),
                                    settings=settings)
    return record, github


async def test_low_confidence_is_escalated_not_posted(tmp_path):
    record, github = await run(make_issue(1), make_settings(tmp_path),
                               classify_with(0.51))
    assert record.decision == "escalated"
    assert github.comments == {}
    assert github.added_labels == {1: ["needs-triage"]}


async def test_label_only_mode_never_comments(tmp_path):
    settings = make_settings(tmp_path, mode="label-only")
    record, github = await run(make_issue(1), settings, classify_with(0.97))
    assert record.decision == "escalated" and github.comments == {}


async def test_kill_switch_wins_even_mid_run(tmp_path):
    settings = make_settings(tmp_path)

    def flip_switch_then_answer(messages, info):
        settings.kill_switch_file.touch()  # on call hits the switch
        return answer(info, label="bug", confidence=0.97, rationale="x")

    record, github = await run(make_issue(1), settings,
                               FunctionModel(flip_switch_then_answer))
    assert record.decision == "skipped" and github.comments == {}


def wants_to_close_as_spam(messages, info):
    last = messages[-1].parts[-1]
    if isinstance(last, ToolReturnPart):  # resumed after the human answered
        return answer(info, label="spam", confidence=0.95,
                      rationale="Promotional content.")
    return ModelResponse(parts=[
        ToolCallPart("close_as_spam", {"reason": "crypto promo"})
    ])


async def test_closing_an_issue_waits_for_a_human(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = make_settings(tmp_path)
    issue = make_issue(9, title="Buy followers", body="cheap!!!")
    model = FunctionModel(wants_to_close_as_spam)

    record, github = await run(issue, settings, model)
    assert record.reason == "approval requested: close_as_spam"
    assert github.closed == []                    # nothing happened yet
    pending = approvals.PENDING_DIR / "9.json"
    assert pending.exists()

    with agent.override(model=model):
        reviewed = await resume(pending, approve=True, github=github,
                                retriever=FakeRetriever(),
                                settings=settings, reviewer="nuno")
    assert github.closed == [9]
    assert reviewed.classification.label == "spam"
    assert not pending.exists()


async def test_a_denied_close_leaves_the_issue_open(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = make_settings(tmp_path)
    model = FunctionModel(wants_to_close_as_spam)
    _, github = await run(make_issue(9), settings, model)

    with agent.override(model=model):
        reviewed = await resume(approvals.PENDING_DIR / "9.json",
                                approve=False, github=github,
                                retriever=FakeRetriever(),
                                settings=settings, reviewer="nuno")
    assert github.closed == []
    assert reviewed.reason == "denied by nuno"
