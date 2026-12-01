# migrate_comments.py
"""Rewrite schema-1 bot comments (chapter 3) in the schema-2 format."""
import re
import sys

from dotenv import load_dotenv

from comment import format_comment, parse_marker
from github_client import GitHubClient
from models import IssueClassification
from settings import Settings

V1_FIELDS = re.compile(
    r"Classification: `(?P<label>[\w-]+)`\s*"
    r"- Confidence: (?P<pct>\d+)%\s*"
    r"- Rationale: (?P<rationale>.*?)\n\n",
    re.DOTALL,
)


def upgrade_v1_comment(body: str) -> str | None:
    marker = parse_marker(body)
    if marker is None or marker["schema"] != 1:
        return None  # not ours, or already current
    match = V1_FIELDS.search(body)
    if match is None:
        return None
    classification = IssueClassification(
        label=match["label"],
        confidence=int(match["pct"]) / 100,
        rationale=match["rationale"][:400],
    )
    # chapter 3 comments came from the unversioned prompt: call it v1
    return format_comment(classification, prompt_version="v1")


def main(dry_run: bool) -> None:
    load_dotenv()
    settings = Settings.from_env()
    github = GitHubClient(settings.github_token)
    issues = github.list_open_issues_since(settings.repo,
                                           "1970-01-01T00:00:00Z")
    for issue in issues:
        for comment in github.list_comments(settings.repo,
                                            issue["number"]):
            new_body = upgrade_v1_comment(comment["body"])
            if new_body is None:
                continue
            print(f"#{issue['number']}: upgrading comment {comment['id']}")
            if not dry_run:
                github.update_comment(settings.repo, comment["id"],
                                      new_body)
    github.close()


if __name__ == "__main__":
    main(dry_run="--apply" not in sys.argv)
