# models.py
from typing import Literal

from pydantic import BaseModel, Field


class IssueClassification(BaseModel):
    label: Literal["bug", "feature-request", "question", "duplicate", "spam"]
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
