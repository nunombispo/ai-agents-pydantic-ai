# retrieval.py
import asyncio
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel
from pydantic_ai import Embedder

DEFAULT_EMBEDDING_MODEL = "voyageai:voyage-3.5-lite"
WORD = re.compile(r"[a-z0-9_]+")


class RelatedIssue(BaseModel):
    number: int
    title: str
    score: float | None = None  # None when the backend gives no score


class Retriever(Protocol):
    last_top_score: float | None

    async def search(self, query: str, k: int = 5) -> list[RelatedIssue]:
        ...


class GitHubSearchRetriever:
    """Chapter 4: keyword search through the GitHub Search API."""

    last_top_score: float | None = None

    def __init__(self, github, repo: str) -> None:
        self.github = github
        self.repo = repo

    async def search(self, query: str, k: int = 5) -> list[RelatedIssue]:
        items = await asyncio.to_thread(
            self.github.search_issues, self.repo, query, k
        )
        return [
            RelatedIssue(number=i["number"], title=i["title"])
            for i in items
        ]


@dataclass
class IndexedIssue:
    number: int
    title: str
    text: str
    embedding: list[float]


def issue_text(issue: dict) -> str:
    """The text we embed: title first, then the start of the body."""
    body = (issue.get("body") or "")[:1500]
    return f"{issue['title']}\n\n{body}"


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(
        sum(y * y for y in b)
    )
    return dot / norm if norm else 0.0


def keyword_overlap(query: str, text: str) -> float:
    q = set(WORD.findall(query.lower()))
    t = set(WORD.findall(text.lower()))
    return len(q & t) / len(q) if q else 0.0


class EmbeddingRetriever:
    """Chapter 5: hybrid vector + keyword search over closed issues."""

    def __init__(
        self,
        embedder: Embedder,
        issues: list[IndexedIssue],
        *,
        model_name: str,
        min_score: float,
        keyword_weight: float = 0.3,
    ) -> None:
        self.embedder = embedder
        self.issues = issues
        self.model_name = model_name
        self.min_score = min_score
        self.keyword_weight = keyword_weight
        self.last_top_score: float | None = None

    @classmethod
    async def build(
        cls,
        embedder: Embedder,
        issues: list[dict],
        *,
        model_name: str,
        min_score: float,
    ) -> "EmbeddingRetriever":
        texts = [issue_text(i) for i in issues]
        result = await embedder.embed_documents(texts)
        indexed = [
            IndexedIssue(i["number"], i["title"], text, list(vector))
            for i, text, vector in zip(issues, texts, result.embeddings)
        ]
        return cls(
            embedder, indexed, model_name=model_name, min_score=min_score
        )

    async def score_all(self, query: str) -> list[tuple[float, IndexedIssue]]:
        result = await self.embedder.embed_query(query)
        q = list(result.embeddings[0])
        w = self.keyword_weight
        scored = [
            (
                (1 - w) * cosine(q, doc.embedding)
                + w * keyword_overlap(query, doc.text),
                doc,
            )
            for doc in self.issues
        ]
        return sorted(scored, key=lambda pair: pair[0], reverse=True)

    async def search(self, query: str, k: int = 5) -> list[RelatedIssue]:
        scored = await self.score_all(query)
        self.last_top_score = scored[0][0] if scored else None
        return [
            RelatedIssue(number=doc.number, title=doc.title,
                         score=round(score, 3))
            for score, doc in scored[:k]
            if score >= self.min_score
        ]

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({
            "model_name": self.model_name,
            "min_score": self.min_score,
            "keyword_weight": self.keyword_weight,
            "issues": [doc.__dict__ for doc in self.issues],
        }))

    @classmethod
    def load(
        cls, path: Path, embedder: Embedder, model_name: str
    ) -> "EmbeddingRetriever":
        data = json.loads(path.read_text())
        if data["model_name"] != model_name:
            raise ValueError(
                f"index was built with {data['model_name']}, not "
                f"{model_name}; rebuild it and recalibrate min_score"
            )
        return cls(
            embedder,
            [IndexedIssue(**doc) for doc in data["issues"]],
            model_name=model_name,
            min_score=data["min_score"],
            keyword_weight=data["keyword_weight"],
        )
