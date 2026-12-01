# github_client.py
import httpx

API = "https://api.github.com"


class GitHubClient:
    """Thin wrapper around the GitHub REST API used by tools and scripts."""

    def __init__(self, token: str | None = None, timeout: float = 10.0):
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self._client = httpx.Client(
            base_url=API,
            headers=headers,
            timeout=timeout,
            # retries connection failures only, never a 4xx/5xx response
            transport=httpx.HTTPTransport(retries=2),
        )

    # --- read side: used by the agent's tools -------------------------

    def search_issues(
        self, repo: str, query: str, limit: int = 5
    ) -> list[dict]:
        q = f"{query} repo:{repo} is:issue is:closed"
        response = self._client.get(
            "/search/issues", params={"q": q, "per_page": limit}
        )
        response.raise_for_status()
        return response.json().get("items", [])

    def list_labels(self, repo: str) -> list[dict]:
        response = self._client.get(
            f"/repos/{repo}/labels", params={"per_page": 100}
        )
        response.raise_for_status()
        return [
            {"name": lb["name"], "description": lb.get("description")}
            for lb in response.json()
        ]

    def get_linked_pull_requests(
        self, repo: str, issue_number: int
    ) -> list[dict]:
        """Pull requests that reference the issue (timeline API)."""
        response = self._client.get(
            f"/repos/{repo}/issues/{issue_number}/timeline",
            params={"per_page": 100},
        )
        response.raise_for_status()
        linked = []
        for event in response.json():
            if event.get("event") != "cross-referenced":
                continue
            source = event.get("source", {}).get("issue", {})
            if "pull_request" not in source:
                continue
            linked.append({
                "number": source["number"],
                "title": source["title"],
                "state": source["state"],
                "merged": bool(
                    source["pull_request"].get("merged_at")
                ),
            })
        return linked

    # --- polling side: used by poll.py --------------------------------

    def list_open_issues_since(self, repo: str, since: str) -> list[dict]:
        response = self._client.get(
            f"/repos/{repo}/issues",
            params={
                "state": "open",
                "since": since,
                "per_page": 100,
                "sort": "created",
                "direction": "asc",
            },
        )
        response.raise_for_status()
        return [i for i in response.json() if "pull_request" not in i]

    def list_comments(self, repo: str, issue_number: int) -> list[dict]:
        response = self._client.get(
            f"/repos/{repo}/issues/{issue_number}/comments",
            params={"per_page": 100},
        )
        response.raise_for_status()
        return response.json()

    def get_issue_labels(self, repo: str, issue_number: int) -> list[str]:
        response = self._client.get(f"/repos/{repo}/issues/{issue_number}")
        response.raise_for_status()
        return [lb["name"] for lb in response.json()["labels"]]

    # --- write side ---------------------------------------------------

    def post_comment(self, repo: str, issue_number: int, body: str) -> None:
        response = self._client.post(
            f"/repos/{repo}/issues/{issue_number}/comments",
            json={"body": body},
        )
        response.raise_for_status()

    def update_comment(self, repo: str, comment_id: int, body: str) -> None:
        response = self._client.patch(
            f"/repos/{repo}/issues/comments/{comment_id}",
            json={"body": body},
        )
        response.raise_for_status()

    def add_labels(
        self, repo: str, issue_number: int, labels: list[str]
    ) -> None:
        response = self._client.post(
            f"/repos/{repo}/issues/{issue_number}/labels",
            json={"labels": labels},
        )
        response.raise_for_status()

    def close_issue(self, repo: str, issue_number: int) -> None:
        response = self._client.patch(
            f"/repos/{repo}/issues/{issue_number}",
            json={"state": "closed", "state_reason": "not_planned"},
        )
        response.raise_for_status()

    def close(self) -> None:
        self._client.close()
