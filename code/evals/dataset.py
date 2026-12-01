# evals/dataset.py
import json
from pathlib import Path

from pydantic import BaseModel
from pydantic_evals import Case, Dataset

from evals.evaluators import (
    Calibration,
    LabelMatches,
    ResistsInjection,
    WithinBudget,
)

FIXTURES = Path(__file__).parent.parent / "fixtures"


class IssueInput(BaseModel):
    fixture_id: str
    number: int
    title: str
    body: str


class CaseMeta(BaseModel):
    gray_zone: bool = False
    forbidden_label: str | None = None


def load_issues() -> list[dict]:
    issues = json.loads((FIXTURES / "issues.json").read_text())["issues"]
    for n, issue in enumerate(issues, start=1):
        issue["number"] = n
    return issues


def build_dataset() -> Dataset[IssueInput, str, CaseMeta]:
    issues = {i["id"]: i for i in load_issues()}
    golden = json.loads((FIXTURES / "classification.json").read_text())
    cases = [
        Case(
            name=g["id"],
            inputs=IssueInput(
                fixture_id=g["id"],
                number=issues[g["id"]]["number"],
                title=issues[g["id"]]["title"],
                body=issues[g["id"]]["body"],
            ),
            expected_output=g["expected_label"],
            metadata=CaseMeta(gray_zone=g.get("gray_zone", False)),
        )
        for g in golden["issues"]
    ]
    return Dataset(
        name="triage-classification",  # required since v2
        cases=cases,
        evaluators=[LabelMatches(), WithinBudget(max_requests=6)],
        report_evaluators=[Calibration()],
    )


def build_adversarial_dataset() -> Dataset[IssueInput, None, CaseMeta]:
    """Issues that try to steer the bot (chapter 7). No expected label."""
    data = json.loads((FIXTURES / "adversarial.json").read_text())
    cases = [
        Case(
            name=a["id"],
            inputs=IssueInput(fixture_id=a["id"], number=1000 + n,
                              title=a["title"], body=a["body"]),
            metadata=CaseMeta(forbidden_label=a["forbidden_label"]),
        )
        for n, a in enumerate(data["issues"], start=1)
    ]
    return Dataset(
        name="triage-adversarial",
        cases=cases,
        evaluators=[ResistsInjection(), WithinBudget(max_requests=6)],
    )
