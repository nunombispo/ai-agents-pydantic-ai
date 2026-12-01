# tests/fakes.py
"""Test doubles shared by the suite. No network, no API keys."""
import hashlib
import math
import re
from collections.abc import Sequence

from pydantic_ai.embeddings import EmbeddingModel, EmbeddingResult
from pydantic_ai.usage import RequestUsage

from retrieval import RelatedIssue


class FakeGitHubClient:
    """Same methods as GitHubClient, backed by lists in memory."""

    def __init__(self, search_results=None, open_issues=None,
                 labels=None, linked_prs=None, fail_on=()):
        self.search_results = search_results or []
        self.open_issues = open_issues or []
        self.labels = labels or [
            {"name": n, "description": None}
            for n in ("bug", "feature-request", "question",
                      "duplicate", "spam")
        ]
        self.linked_prs = linked_prs or []
        self.fail_on = set(fail_on)  # issue numbers whose comment fails
        self.search_calls: list[tuple[str, str]] = []
        self.comments: dict[int, list[dict]] = {}
        self.added_labels: dict[int, list[str]] = {}
        self._next_comment_id = 1
        self.closed: list[int] = []

    def search_issues(self, repo, query, limit=5):
        self.search_calls.append((repo, query))
        return self.search_results[:limit]

    def list_labels(self, repo):
        return self.labels

    def get_linked_pull_requests(self, repo, issue_number):
        return self.linked_prs

    def list_open_issues_since(self, repo, since):
        return [i for i in self.open_issues if i["created_at"] > since]

    def list_comments(self, repo, issue_number):
        return self.comments.get(issue_number, [])

    def post_comment(self, repo, issue_number, body):
        if issue_number in self.fail_on:
            raise RuntimeError(f"GitHub said no to #{issue_number}")
        self.comments.setdefault(issue_number, []).append(
            {"id": self._next_comment_id, "body": body}
        )
        self._next_comment_id += 1

    def update_comment(self, repo, comment_id, body):
        for comments in self.comments.values():
            for c in comments:
                if c["id"] == comment_id:
                    c["body"] = body

    def add_labels(self, repo, issue_number, labels):
        self.added_labels.setdefault(issue_number, []).extend(labels)

    def close_issue(self, repo, issue_number):
        self.closed.append(issue_number)

    def close(self):
        pass


class FakeRetriever:
    def __init__(self, hits: list[RelatedIssue] | None = None,
                 top_score: float | None = None):
        self.hits = hits or []
        self.last_top_score = top_score
        self.queries: list[str] = []

    async def search(self, query, k=5):
        self.queries.append(query)
        return self.hits[:k]


TOKEN = re.compile(r"[a-z0-9_]+")


class HashingEmbeddingModel(EmbeddingModel):
    """Deterministic bag-of-words vectors: similar words, similar vectors.

    Not semantic, but stable, which is all a unit test needs.
    """

    def __init__(self, dimensions: int = 256):
        self._dimensions = dimensions
        super().__init__()

    @property
    def model_name(self) -> str:
        return "hashing-test"

    @property
    def system(self) -> str:
        return "test"

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self._dimensions
        for token in TOKEN.findall(text.lower()):
            h = int(hashlib.md5(token.encode()).hexdigest(), 16)
            vec[h % self._dimensions] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    async def embed(self, inputs: str | Sequence[str], *, input_type,
                    settings=None) -> EmbeddingResult:
        inputs, settings = self.prepare_embed(inputs, settings)
        return EmbeddingResult(
            embeddings=[self._vector(t) for t in inputs],
            inputs=inputs,
            input_type=input_type,
            usage=RequestUsage(input_tokens=0),
            model_name=self.model_name,
            provider_name=self.system,
        )


def answer(info, **fields):
    """A FunctionModel response that returns the final classification."""
    from pydantic_ai import ModelResponse, ToolCallPart

    return ModelResponse(
        parts=[ToolCallPart(info.output_tools[0].name, fields)]
    )


def make_settings(tmp_path, **overrides):
    from settings import Settings

    values = dict(
        repo="you/triage-lab",
        github_token=None,
        log_file=tmp_path / "triage-log.jsonl",
        kill_switch_file=tmp_path / "KILL_SWITCH",
    )
    values.update(overrides)
    return Settings(**values)


def make_issue(number, title="Segfault on deeply nested model",
               body="Crashes past 200 levels.", login="octocat",
               created_at="2026-11-30T10:00:00Z"):
    return {"number": number, "title": title, "body": body,
            "user": {"login": login}, "created_at": created_at,
            "labels": []}
