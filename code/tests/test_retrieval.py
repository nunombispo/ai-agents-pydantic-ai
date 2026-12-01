# tests/test_retrieval.py
import pytest
from pydantic_ai import Embedder

from retrieval import EmbeddingRetriever
from retrieval_eval import evaluate_retrieval
from tests.fakes import HashingEmbeddingModel


@pytest.fixture
def embedder() -> Embedder:
    return Embedder(HashingEmbeddingModel())


ISSUES = [
    {"number": 1, "title": "JSON parsing fails on trailing comma",
     "body": "strict mode rejects {\"a\": 1,}"},
    {"number": 2, "title": "UUID4 field accepts UUID1 values",
     "body": "version nibble is not checked"},
    {"number": 3, "title": "How do I serialize with aliases?",
     "body": "model_dump by_alias question"},
]


async def test_similar_issue_ranks_first(embedder):
    retriever = await EmbeddingRetriever.build(
        embedder, ISSUES, model_name="hashing-test", min_score=0.0
    )
    hits = await retriever.search("trailing comma breaks JSON parsing")
    assert hits[0].number == 1
    assert retriever.last_top_score == pytest.approx(hits[0].score, abs=1e-3)


async def test_floor_drops_weak_matches_but_keeps_the_top_score(embedder):
    retriever = await EmbeddingRetriever.build(
        embedder, ISSUES, model_name="hashing-test", min_score=0.99
    )
    hits = await retriever.search("completely unrelated words here")
    assert hits == []                          # nothing passes the floor
    assert retriever.last_top_score is not None  # but we can log it


async def test_index_refuses_a_different_embedding_model(embedder, tmp_path):
    retriever = await EmbeddingRetriever.build(
        embedder, ISSUES, model_name="hashing-test", min_score=0.3
    )
    path = tmp_path / "index.json"
    retriever.save(path)
    with pytest.raises(ValueError, match="rebuild it"):
        EmbeddingRetriever.load(path, embedder, "voyageai:voyage-4")


async def test_golden_set_recall_gate(embedder):
    report = await evaluate_retrieval(embedder, "hashing-test", k=5)
    assert report.recall_at_k >= 0.8  # the CI gate from chapter 5
    assert 0.0 < report.suggested_floor() <= min(report.relevant_scores)
