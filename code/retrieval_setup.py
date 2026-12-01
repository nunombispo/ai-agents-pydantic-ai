# retrieval_setup.py
from pydantic_ai import Embedder

from retrieval import EmbeddingRetriever, GitHubSearchRetriever
from settings import Settings


async def load_retriever(settings: Settings, github):
    """Embedding index when one has been built, keyword search otherwise."""
    if settings.index_file.exists():
        embedder = Embedder(settings.embedding_model)
        return EmbeddingRetriever.load(
            settings.index_file, embedder, settings.embedding_model
        )
    print("No issue index found; falling back to GitHub keyword search.")
    return GitHubSearchRetriever(github, settings.repo)
