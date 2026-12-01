# classify.py
"""Batch run over the closed triage-lab fixtures (chapters 2 and 4)."""
import asyncio
from decimal import Decimal

from dotenv import load_dotenv
from pydantic_ai.exceptions import UsageLimitExceeded

from agent import agent
from deps import Deps
from fetch_issues import fetch_closed_issues
from github_client import GitHubClient
from retrieval_setup import load_retriever
from security import wrap_untrusted_issue
from settings import Settings
from triage import usage_limits


async def classify_issue(issue: dict, deps: Deps, settings: Settings):
    prompt = wrap_untrusted_issue(issue["title"], issue["body"])
    try:
        result = await agent.run(prompt, deps=deps,
                                 usage_limits=usage_limits(settings))
    except UsageLimitExceeded:
        return None  # an escalation, not a crash
    return result


async def main() -> None:
    load_dotenv()  # entry points load .env; library modules never do
    settings = Settings.from_env()
    github = GitHubClient(settings.github_token)
    retriever = await load_retriever(settings, github)
    issues = fetch_closed_issues(settings.repo,
                                 token=settings.github_token)
    print(f"Fetched {len(issues)} issues\n")

    total_tokens, total_cost, agree = 0, Decimal(0), 0
    for issue in issues:
        deps = Deps(github=github, repo=settings.repo,
                    retriever=retriever, issue_number=issue["number"],
                    prompt_version=settings.stable_prompt)
        result = await classify_issue(issue, deps, settings)
        if result is None:
            print(f"ESCALATE #{issue['number']:4d} budget exceeded")
            continue
        out = result.output
        human = [label["name"] for label in issue["labels"]]
        match = "ok  " if out.label in human else "MISS"
        agree += out.label in human
        total_tokens += result.usage.total_tokens
        total_cost += result.usage.cost or 0
        print(f"{match} #{issue['number']:4d} {out.label:15s} "
              f"({out.confidence:.2f}) {issue['title'][:40]}")

    github.close()
    print(f"\n{agree}/{len(issues)} agree with the human label -- "
          f"{total_tokens:,} tokens -- ${total_cost:.4f}")


if __name__ == "__main__":
    asyncio.run(main())
