# tests/test_poll.py
from datetime import datetime, timedelta, timezone

import pytest
from pydantic_ai.models.function import FunctionModel

import poll
from agent import agent
from tests.fakes import (
    FakeGitHubClient,
    FakeRetriever,
    answer,
    make_issue,
    make_settings,
)


def confident_bug(messages, info):
    return answer(info, label="bug", confidence=0.9, rationale="Crash.")


@pytest.fixture
def in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # .last_run and logs land in tmp
    return tmp_path


def issues(*numbers):
    # After today's UTC midnight so a lost watermark (defaults to midnight)
    # still sees them as new.
    base = datetime.now(timezone.utc).replace(microsecond=0) - timedelta(hours=1)
    return [
        make_issue(
            n,
            created_at=(base + timedelta(seconds=n)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        for n in numbers
    ]


async def test_second_run_posts_nothing_new(in_tmp):
    github = FakeGitHubClient(open_issues=issues(1, 2))
    settings = make_settings(in_tmp)
    with agent.override(model=FunctionModel(confident_bug)):
        await poll.run_once(settings, github, FakeRetriever())
        poll.WATERMARK_FILE.unlink(missing_ok=True)  # simulate a lost watermark
        await poll.run_once(settings, github, FakeRetriever())
    assert {n: len(c) for n, c in github.comments.items()} == {1: 1, 2: 1}


async def test_a_poison_issue_does_not_stall_the_queue(in_tmp):
    open_issues = issues(1, 2, 3)
    github = FakeGitHubClient(open_issues=open_issues, fail_on={2})
    settings = make_settings(in_tmp)
    with agent.override(model=FunctionModel(confident_bug)):
        failures = await poll.run_once(settings, github, FakeRetriever())
        again = await poll.run_once(settings, github, FakeRetriever())
    assert failures == 1 and again == 0     # #2 is not retried forever
    assert sorted(github.comments) == [1, 3]
    assert github.added_labels[2] == ["needs-triage"]
    assert poll.read_since() == open_issues[-1]["created_at"]


async def test_kill_switch_stops_the_batch(in_tmp):
    github = FakeGitHubClient(open_issues=issues(1, 2))
    settings = make_settings(in_tmp)
    settings.kill_switch_file.touch()
    with agent.override(model=FunctionModel(confident_bug)):
        await poll.run_once(settings, github, FakeRetriever())
    assert github.comments == {}
