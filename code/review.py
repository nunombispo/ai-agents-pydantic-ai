# review.py
"""Answer the bot's approval requests: list, approve or deny."""
import asyncio
import getpass
import sys
from pathlib import Path

from dotenv import load_dotenv
from pydantic_ai import DeferredToolResults, ToolDenied

import approvals
from agent import agent
from deps import Deps
from github_client import GitHubClient
from models import IssueClassification
from moderation import moderation_tools
from record import TriageRecord, append_record
from retrieval_setup import load_retriever
from settings import Settings


async def resume(path: Path, approve: bool, *, github, retriever,
                 settings: Settings, reviewer: str) -> TriageRecord:
    data, messages = approvals.load(path)
    answer = True if approve else ToolDenied(
        f"Denied by {reviewer}. Do not close the issue; classify it."
    )
    results = DeferredToolResults(approvals={
        a["tool_call_id"]: answer for a in data["approvals"]
    })
    deps = Deps(github=github, repo=settings.repo, retriever=retriever,
                issue_number=data["issue_number"],
                prompt_version=data["prompt_version"])
    result = await agent.run(
        message_history=messages, deferred_tool_results=results,
        deps=deps, toolsets=[moderation_tools],
        model=settings.model,
    )
    output = result.output
    record = TriageRecord(
        issue_number=data["issue_number"],
        decision="escalated",
        reason=f"{'approved' if approve else 'denied'} by {reviewer}",
        classification=output
        if isinstance(output, IssueClassification) else None,
        prompt_version=data["prompt_version"],
        model=settings.model,
        cost_usd=result.usage.cost,
    )
    append_record(record, settings.log_file)
    path.unlink()
    return record


async def main(argv: list[str]) -> None:
    load_dotenv()
    settings = Settings.from_env()
    pending = sorted(approvals.PENDING_DIR.glob("*.json"))
    if len(argv) < 2:
        for path in pending:
            data, _ = approvals.load(path)
            for a in data["approvals"]:
                print(f"#{data['issue_number']}: {a['tool_name']} "
                      f"{a['args']}")
        if not pending:
            print("Nothing waiting for review.")
        return
    number, verdict = argv[0], argv[1]
    github = GitHubClient(settings.github_token)
    retriever = await load_retriever(settings, github)
    record = await resume(
        approvals.PENDING_DIR / f"{number}.json", verdict == "approve",
        github=github, retriever=retriever, settings=settings,
        reviewer=getpass.getuser(),
    )
    github.close()
    print(f"#{number}: {record.reason}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
