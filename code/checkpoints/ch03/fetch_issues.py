# fetch_issues.py
import os

import httpx

DEFAULT_REPO = "nunombispo/triage-lab"


def fetch_closed_issues(
    repo: str | None = None,
    limit: int = 50,
    token: str | None = None,
) -> list[dict]:
    repo = repo or os.getenv("GITHUB_REPO", DEFAULT_REPO)
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    issues: list[dict] = []
    page = 1
    while len(issues) < limit:
        response = httpx.get(
            f"https://api.github.com/repos/{repo}/issues",
            params={
                "state": "closed",
                "per_page": min(limit, 100),
                "page": page,
            },
            headers=headers,
            timeout=10.0,
        )
        response.raise_for_status()
        page_items = response.json()
        if not page_items:
            break
        issues.extend(i for i in page_items if "pull_request" not in i)
        page += 1

    return issues[:limit]
