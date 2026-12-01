# poll.py
import asyncio
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv()

from agent import agent  # noqa: E402
from comment import format_comment, post_comment  # noqa: E402

REPO = os.getenv("GITHUB_REPO", "nunombispo/triage-lab")
TOKEN = os.environ["GITHUB_TOKEN"]
LAST_RUN_FILE = Path(".last_run")


def read_since() -> str:
    if LAST_RUN_FILE.exists():
        return LAST_RUN_FILE.read_text().strip()
    midnight = datetime.now(timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    return midnight.strftime("%Y-%m-%dT%H:%M:%SZ")


def write_since(ts: str) -> None:
    LAST_RUN_FILE.write_text(ts)


def fetch_new_issues(since: str) -> list[dict]:
    response = httpx.get(
        f"https://api.github.com/repos/{REPO}/issues",
        params={"state": "open", "since": since, "per_page": 100,
                "sort": "created", "direction": "asc"},
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {TOKEN}",
        },
        timeout=10.0,
    )
    response.raise_for_status()
    return [
        i for i in response.json()
        if "pull_request" not in i and i["created_at"] > since
    ]


async def process_issue(issue: dict) -> None:
    text = f"Title: {issue['title']}\n\nBody:\n{(issue['body'] or '')[:1500]}"
    result = await agent.run(text)
    post_comment(REPO, issue["number"], format_comment(result.output), TOKEN)
    print(f"  #{issue['number']} -> {result.output.label} "
          f"({result.output.confidence:.0%})")


async def main() -> int:
    since = read_since()
    issues = fetch_new_issues(since)
    print(f"Found {len(issues)} new issue(s) since {since}")
    failures = 0
    for issue in issues:
        try:
            await process_issue(issue)
        except Exception as exc:
            failures += 1
            print(f"  #{issue['number']} -> FAILED: {exc!r}", file=sys.stderr)
        write_since(issue["created_at"])  # advance past it either way
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
