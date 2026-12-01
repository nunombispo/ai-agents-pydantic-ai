# comment.py
import httpx

from models import IssueClassification

COMMENT_TEMPLATE = """\
**[Maintainer Bot]** Automated triage:

- Classification: `{label}`
- Confidence: {confidence:.0%}
- Rationale: {rationale}

*If this label is wrong, change it. A maintainer reviews every \
correction.*"""


def format_comment(classification: IssueClassification) -> str:
    return COMMENT_TEMPLATE.format(
        label=classification.label,
        confidence=classification.confidence,
        rationale=classification.rationale,
    )


def post_comment(repo: str, issue_number: int, body: str, token: str) -> None:
    response = httpx.post(
        f"https://api.github.com/repos/{repo}/issues/{issue_number}/comments",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
        },
        json={"body": body},
        timeout=10.0,
    )
    response.raise_for_status()
