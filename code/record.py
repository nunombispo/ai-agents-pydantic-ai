# record.py
"""The published contract: what the bot did, versioned."""
import json
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from models import IssueClassification

SCHEMA_VERSION = 2
Decision = Literal["commented", "escalated", "skipped", "error"]


class TriageRecord(BaseModel):
    schema_version: int = SCHEMA_VERSION
    issue_number: int
    reporter: str | None = None
    decision: Decision
    reason: str
    classification: IssueClassification | None = None
    prompt_version: str
    model: str
    top_retrieval_score: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    requests: int = 0
    tool_calls: int = 0
    cost_usd: Decimal | None = None
    duration_s: float = 0.0
    trace_id: str | None = None
    at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


def append_record(record: TriageRecord, path: Path) -> None:
    """One JSON object per line: grep-able, diff-able, loadable."""
    with path.open("a") as f:
        f.write(record.model_dump_json() + "\n")


def load_records(path: Path) -> list[TriageRecord]:
    if not path.exists():
        return []
    return [
        TriageRecord.model_validate(json.loads(line))
        for line in path.read_text().splitlines()
        if line.strip()
    ]
