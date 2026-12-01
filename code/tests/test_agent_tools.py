# tests/test_agent_tools.py
import pytest
from pydantic_ai import (
    ModelMessage,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UsageLimits,
)
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from agent import agent
from deps import Deps
from retrieval import GitHubSearchRetriever
from tests.fakes import FakeGitHubClient

ISSUE_TEXT = (
    "Title: Segfault on deeply nested model\n\n"
    "Body: crashes past 200 levels."
)
LABELS = {"bug", "feature-request", "question", "duplicate", "spam"}


def make_deps(fake_client: FakeGitHubClient) -> Deps:
    repo = "you/triage-lab"
    return Deps(
        github=fake_client,
        repo=repo,
        retriever=GitHubSearchRetriever(fake_client, repo),
        issue_number=51,
    )


async def test_empty_lookup_still_produces_valid_classification():
    fake_client = FakeGitHubClient(search_results=[])
    deps = make_deps(fake_client)

    with agent.override(model=TestModel()):
        result = await agent.run(ISSUE_TEXT, deps=deps)

    assert result.output.label in LABELS
    assert fake_client.search_calls  # the tool ran, found nothing,
    # and the contract was still satisfied: validation is not evidence


def call_lookup_then_classify_as_duplicate(
    messages: list[ModelMessage], info: AgentInfo
) -> ModelResponse:
    """Call look_up_related_issues once, then classify as duplicate."""
    last_part = messages[-1].parts[-1]
    if not isinstance(last_part, ToolReturnPart):
        return ModelResponse(parts=[
            ToolCallPart(
                "look_up_related_issues",
                {"query": "Segfault on deeply nested model"},
            )
        ])
    return ModelResponse(parts=[
        ToolCallPart(
            "final_result",
            {
                "label": "duplicate",
                "confidence": 0.92,
                "rationale": "Matches closed issue 2.",
                "duplicate_of": 2,
            },
        )
    ])


async def test_looks_up_related_issues_before_classifying():
    fake_client = FakeGitHubClient(search_results=[
        {"number": 2, "title": "Segfault on deeply nested model"},
    ])
    deps = make_deps(fake_client)

    model = FunctionModel(call_lookup_then_classify_as_duplicate)
    with agent.override(model=model):
        result = await agent.run(ISSUE_TEXT, deps=deps)

    assert fake_client.search_calls == [
        ("you/triage-lab", "Segfault on deeply nested model")
    ]
    assert result.output.label == "duplicate"
    assert result.output.duplicate_of == 2


def call_list_labels_forever(
    messages: list[ModelMessage], info: AgentInfo
) -> ModelResponse:
    """A model that never stops asking for more context."""
    return ModelResponse(parts=[ToolCallPart("list_repo_labels", {})])


async def test_agent_respects_request_budget():
    deps = make_deps(FakeGitHubClient())
    with agent.override(model=FunctionModel(call_list_labels_forever)):
        with pytest.raises(UsageLimitExceeded, match="request_limit"):
            await agent.run(ISSUE_TEXT, deps=deps,
                            usage_limits=UsageLimits(request_limit=3))


async def test_agent_respects_tool_call_budget():
    deps = make_deps(FakeGitHubClient())
    with agent.override(model=FunctionModel(call_list_labels_forever)):
        with pytest.raises(UsageLimitExceeded, match="tool_calls_limit"):
            await agent.run(ISSUE_TEXT, deps=deps,
                            usage_limits=UsageLimits(tool_calls_limit=2))


async def test_default_budget_is_fifty_requests():
    deps = make_deps(FakeGitHubClient())
    with agent.override(model=FunctionModel(call_list_labels_forever)):
        with pytest.raises(UsageLimitExceeded, match="of 50"):
            await agent.run(ISSUE_TEXT, deps=deps)
