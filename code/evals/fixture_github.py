# evals/fixture_github.py
import json

from evals.dataset import FIXTURES


class FixtureGitHub:
    """Read-only GitHub stand-in for evals: labels from triage-lab."""

    def __init__(self) -> None:
        data = json.loads((FIXTURES / "issues.json").read_text())
        self.labels = [{"name": n, "description": None}
                       for n in data["repo_labels"]]

    def list_labels(self, repo):
        return self.labels

    def get_linked_pull_requests(self, repo, issue_number):
        return []
