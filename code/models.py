# models.py
from typing import Literal

from pydantic import BaseModel, Field

Label = Literal["bug", "feature-request", "question", "duplicate", "spam"]
LABELS: tuple[str, ...] = (
    "bug", "feature-request", "question", "duplicate", "spam",
)


class IssueClassification(BaseModel):
    """What the model must return. Every field is part of the contract."""

    label: Label = Field(
        description="Exactly one triage category for the issue."
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "How likely the label is correct, 0.0-1.0. Use values below "
            "0.6 when the issue sits between two categories."
        ),
    )
    rationale: str = Field(
        max_length=400,
        description=(
            "One or two plain sentences on the signals behind the label. "
            "No links, no @mentions, no markdown."
        ),
    )
    duplicate_of: int | None = Field(
        default=None,
        description=(
            "Issue number of the original. Only when label is "
            "'duplicate', and only a number look_up_related_issues "
            "returned in this run."
        ),
    )
