# rollout.py
"""Which prompt version and which model handle a given issue."""
import hashlib

from models import IssueClassification


def bucket(issue_number: int, salt: str = "triage") -> int:
    """Stable 0-99 bucket: the same issue always lands in the same one."""
    digest = hashlib.sha256(f"{salt}:{issue_number}".encode()).hexdigest()
    return int(digest[:8], 16) % 100


def choose_prompt(
    issue_number: int,
    stable: str,
    candidate: str | None,
    canary_percent: int,
) -> str:
    if candidate is None or canary_percent <= 0:
        return stable
    salt = f"{stable}->{candidate}"  # a new canary reshuffles buckets
    return candidate if bucket(issue_number, salt) < canary_percent else stable


def needs_second_opinion(
    first: IssueClassification, confidence_floor: float
) -> bool:
    """Escalate from the cheap model to the strong one (chapter 11)."""
    return (
        first.confidence < confidence_floor
        or first.label == "duplicate"
    )
