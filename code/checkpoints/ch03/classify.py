# classify.py
import asyncio
import os
from decimal import Decimal

from dotenv import load_dotenv

load_dotenv()  # before importing the agent: it reads ANTHROPIC_API_KEY

from agent import agent  # noqa: E402
from fetch_issues import fetch_closed_issues  # noqa: E402


async def classify_issue(issue: dict) -> dict:
    text = f"Title: {issue['title']}\n\nBody:\n{(issue['body'] or '')[:1500]}"
    result = await agent.run(text)
    return {
        "number": issue["number"],
        "title": issue["title"],
        "human_labels": [label["name"] for label in issue["labels"]],
        "agent_label": result.output.label,
        "confidence": result.output.confidence,
        "tokens": result.usage.total_tokens,
        "cost": result.usage.cost or Decimal(0),
    }


async def main() -> None:
    issues = fetch_closed_issues(token=os.getenv("GITHUB_TOKEN"))
    print(f"Fetched {len(issues)} issues\n")

    total_tokens, total_cost = 0, Decimal(0)
    for issue in issues:
        r = await classify_issue(issue)
        total_tokens += r["tokens"]
        total_cost += r["cost"]
        match = "ok  " if r["agent_label"] in r["human_labels"] else "MISS"
        print(
            f"{match} #{r['number']:4d} {r['agent_label']:15s} "
            f"({r['confidence']:.2f}) {r['title'][:40]}"
        )

    print(f"\n{len(issues)} issues -- {total_tokens:,} tokens -- "
          f"${total_cost:.4f}")


if __name__ == "__main__":
    asyncio.run(main())
