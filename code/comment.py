# comment.py
import re

from models import IssueClassification
from record import SCHEMA_VERSION
from security import sanitize_public_text

MARKER = "<!-- triage-bot schema={schema} prompt={prompt} -->"
MARKER_RE = re.compile(
    r"<!-- triage-bot(?: schema=(?P<schema>\d+))?"
    r"(?: prompt=(?P<prompt>[\w.-]+))? -->"
)

COMMENT_TEMPLATE = """\
{marker}
**[Maintainer Bot]** Automated triage:

- Classification: `{label}`
- Confidence: {confidence:.0%}{duplicate}
- Why: {rationale}

*If this label is wrong, change it. A maintainer reviews every \
correction.*"""


def format_comment(
    classification: IssueClassification, prompt_version: str
) -> str:
    duplicate = ""
    if classification.duplicate_of is not None:
        # we build the reference; the model never writes a link
        duplicate = f"\n- Possible duplicate of #{classification.duplicate_of}"
    return COMMENT_TEMPLATE.format(
        marker=MARKER.format(schema=SCHEMA_VERSION, prompt=prompt_version),
        label=classification.label,
        confidence=classification.confidence,
        duplicate=duplicate,
        rationale=sanitize_public_text(classification.rationale),
    )


def parse_marker(body: str) -> dict | None:
    """Read the version marker out of a bot comment, old or new."""
    if body.lstrip().startswith("**[Maintainer Bot]**"):
        # schema 1 (chapter 3) comments carry no marker at all
        return {"schema": 1, "prompt": None}
    match = MARKER_RE.search(body)
    if match is None:
        return None
    return {
        "schema": int(match["schema"] or 1),
        "prompt": match["prompt"],
    }


def find_bot_comment(comments: list[dict]) -> dict | None:
    for comment in comments:
        if parse_marker(comment.get("body", "")) is not None:
            return comment
    return None
