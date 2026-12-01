# slo.py
"""Quality SLOs from the triage log; compares canary against stable."""
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from record import TriageRecord, load_records

SLO = {  # example targets: set your own from a month of real traffic
    "max_escalation_rate": 0.35,
    "max_correction_rate": 0.10,
    "max_error_rate": 0.02,
    "max_p95_cost_usd": 0.04,
}
CANARY_TOLERANCE = 0.05  # candidate may be at most 5 points worse


@dataclass
class Stats:
    n: int
    escalation_rate: float
    correction_rate: float
    error_rate: float
    p95_cost_usd: float


def p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]


def compute(records: list[TriageRecord],
            current_labels: dict[int, list[str]]) -> Stats:
    live = [r for r in records if not r.reason.startswith("shadow")
            and r.decision != "skipped"]
    n = len(live)
    if n == 0:
        return Stats(0, 0.0, 0.0, 0.0, 0.0)
    commented = [r for r in live if r.decision == "commented"]
    corrected = [
        r for r in commented
        if r.issue_number in current_labels
        and r.classification.label not in current_labels[r.issue_number]
    ]
    return Stats(
        n=n,
        escalation_rate=sum(r.decision == "escalated" for r in live) / n,
        correction_rate=len(corrected) / len(commented)
        if commented else 0.0,
        error_rate=sum(r.decision == "error" for r in live) / n,
        # unknown cost (no price data) is left out, not counted as zero
        p95_cost_usd=p95([float(r.cost_usd) for r in live
                          if r.cost_usd is not None]),
    )


def breaches(stats: Stats) -> list[str]:
    out = []
    if stats.escalation_rate > SLO["max_escalation_rate"]:
        out.append(f"escalation rate {stats.escalation_rate:.0%}")
    if stats.correction_rate > SLO["max_correction_rate"]:
        out.append(f"correction rate {stats.correction_rate:.0%}")
    if stats.error_rate > SLO["max_error_rate"]:
        out.append(f"error rate {stats.error_rate:.0%}")
    if stats.p95_cost_usd > SLO["max_p95_cost_usd"]:
        out.append(f"p95 cost ${stats.p95_cost_usd:.4f}")
    return out


def canary_verdict(stable: Stats, candidate: Stats,
                   min_samples: int = 20) -> str:
    if candidate.n < min_samples:
        return "wait"
    worse = (
        candidate.escalation_rate - stable.escalation_rate
        > CANARY_TOLERANCE
        or candidate.correction_rate - stable.correction_rate
        > CANARY_TOLERANCE
        or breaches(candidate)
    )
    return "rollback" if worse else "promote"


def window(records: list[TriageRecord], days: int) -> list[TriageRecord]:
    since = datetime.now(timezone.utc) - timedelta(days=days)
    return [r for r in records if r.at >= since]


def main() -> int:
    from dotenv import load_dotenv

    from github_client import GitHubClient
    from settings import Settings

    load_dotenv()
    settings = Settings.from_env()
    records = window(load_records(Path(settings.log_file)), days=7)
    github = GitHubClient(settings.github_token)
    labels = {}
    for r in records:
        if r.decision == "commented" and r.issue_number not in labels:
            labels[r.issue_number] = github.get_issue_labels(
                settings.repo, r.issue_number
            )
    github.close()

    by_version: dict[str, list[TriageRecord]] = {}
    for r in records:
        by_version.setdefault(r.prompt_version, []).append(r)
    for version, recs in sorted(by_version.items()):
        s = compute(recs, labels)
        print(f"{version}: n={s.n} escalated={s.escalation_rate:.0%} "
              f"corrected={s.correction_rate:.0%} "
              f"errors={s.error_rate:.0%} p95=${s.p95_cost_usd:.4f}")
    overall = compute(records, labels)
    problems = breaches(overall)
    if settings.candidate_prompt:
        verdict = canary_verdict(
            compute(by_version.get(settings.stable_prompt, []), labels),
            compute(by_version.get(settings.candidate_prompt, []), labels),
        )
        print(f"canary {settings.candidate_prompt}: {verdict}")
        if verdict == "rollback":
            problems.append("canary is worse than stable")
    for p in problems:
        print(f"SLO BREACH: {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
