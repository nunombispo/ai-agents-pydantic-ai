# retrieval_eval.py
"""Recall@k and a score floor for the retriever, on triage-lab's golden set."""
import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from pydantic_ai import Embedder

from retrieval import EmbeddingRetriever, issue_text

FIXTURES = Path(__file__).parent / "fixtures"


@dataclass
class RetrievalReport:
    recall_at_k: float
    k: int
    relevant_scores: list[float]   # score of each expected neighbour
    best_wrong_scores: list[float]  # best non-neighbour per query

    def suggested_floor(self) -> float:
        """Highest floor that keeps every expected neighbour we found."""
        found = [s for s in self.relevant_scores if s > 0]
        return round(min(found), 3) if found else 0.0


def load_fixtures() -> tuple[list[dict], list[dict]]:
    issues = json.loads((FIXTURES / "issues.json").read_text())["issues"]
    for n, issue in enumerate(issues, start=1):
        issue["number"] = n  # stand-in for the number on your fork
    pairs = json.loads((FIXTURES / "retrieval.json").read_text())["pairs"]
    return issues, pairs


async def evaluate_retrieval(embedder: Embedder, model_name: str,
                             k: int = 5) -> RetrievalReport:
    issues, pairs = load_fixtures()
    by_id = {i["id"]: i for i in issues}
    hits = total = 0
    relevant_scores: list[float] = []
    best_wrong: list[float] = []
    for pair in pairs:
        query = by_id[pair["query_id"]]
        corpus = [i for i in issues if i["id"] != query["id"]]
        retriever = await EmbeddingRetriever.build(
            embedder, corpus, model_name=model_name, min_score=0.0
        )
        scored = await retriever.score_all(issue_text(query))
        top_k = {doc.number for _, doc in scored[:k]}
        expected = {by_id[sid]["number"] for sid in pair["similar_ids"]}
        hits += len(top_k & expected)
        total += len(expected)
        relevant_scores += [s for s, d in scored if d.number in expected]
        best_wrong.append(
            next(s for s, d in scored if d.number not in expected)
        )
    return RetrievalReport(hits / total, k, relevant_scores, best_wrong)


async def main() -> None:
    load_dotenv()
    model = sys.argv[1] if len(sys.argv) > 1 else "voyageai:voyage-3.5-lite"
    if model == "hashing-test":  # offline: the deterministic test embedder
        from tests.fakes import HashingEmbeddingModel

        embedder = Embedder(HashingEmbeddingModel())
    else:
        embedder = Embedder(model)
    report = await evaluate_retrieval(embedder, model)
    print(f"{model}: recall@{report.k} = {report.recall_at_k:.2f}")
    lowest = min(report.relevant_scores)
    highest_wrong = max(report.best_wrong_scores)
    print(f"  lowest expected-neighbour score: {lowest:.3f}")
    print(f"  highest wrong top score:         {highest_wrong:.3f}")
    print(f"  suggested RETRIEVAL_MIN_SCORE:   {report.suggested_floor()}")


if __name__ == "__main__":
    asyncio.run(main())
