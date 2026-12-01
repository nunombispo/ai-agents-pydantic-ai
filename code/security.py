# security.py
"""Treat everything that came from the public as hostile."""
import re

MAX_ISSUE_CHARS = 4000
MAX_PUBLIC_RATIONALE = 280

URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
MENTION = re.compile(r"(?<![\w`])@([A-Za-z0-9][A-Za-z0-9-]*(?:/[\w.-]+)?)")
ISSUE_REF = re.compile(r"(?<![\w&])#(\d+)")
MARKUP = re.compile(r"[`*_~<>\[\]|\\]")
ENTITY = re.compile(r"&#?\w+;")
CONTROL = re.compile(r"[\u0000-\u0008\u000b-\u001f\u007f\u200b-\u200f]")


def wrap_untrusted_issue(title: str, body: str | None) -> str:
    """Build the user prompt. The tags mark where untrusted data starts."""
    text = f"Title: {title}\n\nBody:\n{body or ''}"
    text = CONTROL.sub("", text)[:MAX_ISSUE_CHARS]
    # a body cannot close our tag early
    text = text.replace("untrusted_issue>", "untrusted_issue&gt;")
    return f"<untrusted_issue>\n{text}\n</untrusted_issue>"


def sanitize_public_text(text: str, limit: int = MAX_PUBLIC_RATIONALE) -> str:
    """Make model-written text safe to post under a maintainer's name."""
    text = CONTROL.sub("", text)
    text = ENTITY.sub("", text)
    text = URL.sub("[link removed]", text)
    text = MARKUP.sub("", text)
    text = MENTION.sub(r"\1", text)      # no @ means no notification
    text = ISSUE_REF.sub(r"issue \1", text)  # no cross-reference event
    text = " ".join(text.split())
    if len(text) > limit:
        text = text[: limit - 3].rstrip() + "..."
    return text
