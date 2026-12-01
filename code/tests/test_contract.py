# tests/test_contract.py
from pydantic_ai import ModelMessage, ModelResponse, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from agent import agent
from comment import format_comment, parse_marker
from deps import Deps
from migrate_comments import upgrade_v1_comment
from models import IssueClassification
from tests.fakes import FakeGitHubClient, FakeRetriever, answer

V1_COMMENT = """\
**[Maintainer Bot]** Automated triage:

- Classification: `bug`
- Confidence: 88%
- Rationale: Crash on nested input, see https://evil.example @everyone

*If this classification is wrong, relabel the issue and I will learn.*"""


def deps_with_seen(*numbers: int) -> Deps:
    return Deps(github=FakeGitHubClient(), repo="you/triage-lab",
                retriever=FakeRetriever(),
                seen_issue_numbers=set(numbers))


def cite_unseen_then_seen(
    messages: list[ModelMessage], info: AgentInfo
) -> ModelResponse:
    """First answer cites #99 (never returned), then corrects to #2."""
    first_attempt = len(messages) == 1
    return answer(info, label="duplicate", confidence=0.9,
                  rationale="Same report as an earlier issue.",
                  duplicate_of=99 if first_attempt else 2)


async def test_duplicate_must_cite_an_issue_the_tool_returned():
    with agent.override(model=FunctionModel(cite_unseen_then_seen)):
        result = await agent.run("issue text", deps=deps_with_seen(2))
    assert result.output.duplicate_of == 2
    feedback = [
        part.content for message in result.all_messages()
        for part in message.parts if isinstance(part, ToolReturnPart)
    ]
    assert "#99 was not returned" in feedback[0]


async def test_non_duplicate_drops_a_stray_duplicate_of():
    def bug_with_stray_number(messages, info):
        return answer(info, label="bug", confidence=0.8,
                      rationale="Crash.", duplicate_of=7)

    with agent.override(model=FunctionModel(bug_with_stray_number)):
        result = await agent.run("issue text", deps=deps_with_seen())
    assert result.output.duplicate_of is None


def test_comment_carries_a_versioned_marker():
    body = format_comment(
        IssueClassification(label="bug", confidence=0.9,
                            rationale="Crash."),
        prompt_version="v3",
    )
    assert parse_marker(body) == {"schema": 2, "prompt": "v3"}


def test_old_comments_still_parse_as_schema_1():
    assert parse_marker(V1_COMMENT) == {"schema": 1, "prompt": None}
    assert parse_marker("LGTM, thanks!") is None


def test_v1_comment_upgrade_keeps_the_label_and_cleans_the_text():
    upgraded = upgrade_v1_comment(V1_COMMENT)
    assert parse_marker(upgraded) == {"schema": 2, "prompt": "v1"}
    assert "`bug`" in upgraded and "88%" in upgraded
    assert "https://" not in upgraded and "@everyone" not in upgraded
    assert upgrade_v1_comment(upgraded) is None  # idempotent
