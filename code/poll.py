# poll.py
import asyncio
import fcntl
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from github_client import GitHubClient
from observability import setup_observability
from record import append_record
from retrieval_setup import load_retriever
from settings import Settings
from triage import record_failure, triage_issue

WATERMARK_FILE = Path(".last_run")
LOCK_FILE = Path(".poll.lock")


def read_since() -> str:
    if WATERMARK_FILE.exists():
        return WATERMARK_FILE.read_text().strip()
    midnight = datetime.now(timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    return midnight.strftime("%Y-%m-%dT%H:%M:%SZ")


def write_since(ts: str) -> None:
    tmp = WATERMARK_FILE.with_suffix(".tmp")
    tmp.write_text(ts)
    tmp.replace(WATERMARK_FILE)  # atomic: never a half-written file


async def run_once(settings: Settings, github, retriever) -> int:
    since = read_since()
    issues = [
        i for i in github.list_open_issues_since(settings.repo, since)
        if i["created_at"] > since  # `since` filters by *updated*
    ]
    print(f"Found {len(issues)} new issue(s) since {since}")
    failures = 0
    for issue in sorted(issues, key=lambda i: i["created_at"]):
        if settings.killed():
            print("Kill switch is on; stopping.")
            break
        try:
            record = await triage_issue(
                issue, github=github, retriever=retriever,
                settings=settings,
            )
            print(f"  #{issue['number']} -> {record.decision} "
                  f"({record.reason})")
            if settings.shadow and settings.candidate_prompt:
                shadow = await triage_issue(
                    issue, github=github, retriever=retriever,
                    settings=settings, publish=False,
                    prompt_version=settings.candidate_prompt,
                )
                shadow.reason = f"shadow: {shadow.reason}"
                append_record(shadow, settings.log_file)
        except Exception as exc:  # a poison issue must not stall the queue
            failures += 1
            record_failure(issue, exc, github, settings)
            print(f"  #{issue['number']} -> error: {exc!r}",
                  file=sys.stderr)
        write_since(issue["created_at"])  # advance per issue
    return failures


async def main() -> int:
    load_dotenv()
    settings = Settings.from_env()
    setup_observability()
    with LOCK_FILE.open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another poll is still running; exiting.")
            return 0
        github = GitHubClient(settings.github_token)
        try:
            retriever = await load_retriever(settings, github)
            failures = await run_once(settings, github, retriever)
        finally:
            github.close()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
