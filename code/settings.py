# settings.py
"""Runtime configuration. Only entry points call Settings.from_env()."""
import os
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Literal

from agent import MODEL
from prompts import PROMPTS, STABLE_PROMPT

Mode = Literal["off", "label-only", "comment"]


@dataclass(frozen=True)
class Settings:
    repo: str
    github_token: str | None
    model: str = MODEL
    triage_model: str | None = None  # cheap first pass (chapter 11)
    mode: Mode = "comment"
    confidence_floor: float = 0.7
    stable_prompt: str = STABLE_PROMPT
    candidate_prompt: str | None = None
    canary_percent: int = 0
    shadow: bool = False
    max_cost_per_issue: Decimal = Decimal("0.05")
    max_issues_per_reporter_per_day: int = 3
    kill_switch_file: Path = Path("KILL_SWITCH")
    log_file: Path = Path("triage-log.jsonl")
    index_file: Path = Path("issue-index.json")
    embedding_model: str = "voyageai:voyage-3.5-lite"
    webhook_secret: str = ""

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ
        settings = cls(
            repo=env.get("GITHUB_REPO", "nunombispo/triage-lab"),
            github_token=env.get("GITHUB_TOKEN"),
            model=env.get("TRIAGE_MODEL", MODEL),
            triage_model=env.get("TRIAGE_FIRST_PASS_MODEL") or None,
            mode=env.get("TRIAGE_MODE", "comment"),  # type: ignore[arg-type]
            confidence_floor=float(env.get("TRIAGE_CONFIDENCE_FLOOR", 0.7)),
            stable_prompt=env.get("TRIAGE_STABLE_PROMPT", STABLE_PROMPT),
            candidate_prompt=env.get("TRIAGE_CANDIDATE_PROMPT") or None,
            canary_percent=int(env.get("TRIAGE_CANARY_PERCENT", 0)),
            shadow=env.get("TRIAGE_SHADOW", "") == "1",
            max_cost_per_issue=Decimal(
                env.get("TRIAGE_MAX_COST_PER_ISSUE", "0.05")
            ),
            max_issues_per_reporter_per_day=int(
                env.get("TRIAGE_MAX_ISSUES_PER_REPORTER", 3)
            ),
            embedding_model=env.get(
                "EMBEDDING_MODEL", "voyageai:voyage-3.5-lite"
            ),
            webhook_secret=env.get("GITHUB_WEBHOOK_SECRET", ""),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        if self.mode not in ("off", "label-only", "comment"):
            raise ValueError(f"unknown TRIAGE_MODE {self.mode!r}")
        for version in (self.stable_prompt, self.candidate_prompt):
            if version is not None and version not in PROMPTS:
                raise ValueError(f"unknown prompt version {version!r}")
        if not 0 <= self.canary_percent <= 100:
            raise ValueError("TRIAGE_CANARY_PERCENT must be 0-100")

    def killed(self) -> bool:
        """The kill switch: a mode flag or a file anyone on call can touch."""
        return self.mode == "off" or self.kill_switch_file.exists()
