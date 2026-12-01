# build_index.py
"""Embed the closed issues once; poll.py loads the index at startup."""
import asyncio
import os

from dotenv import load_dotenv
from pydantic_ai import Embedder

from fetch_issues import fetch_closed_issues
from retrieval import EmbeddingRetriever
from settings import Settings


async def main() -> None:
    load_dotenv()
    settings = Settings.from_env()
    issues = fetch_closed_issues(settings.repo, limit=500,
                                 token=settings.github_token)
    embedder = Embedder(settings.embedding_model)
    retriever = await EmbeddingRetriever.build(
        embedder, issues,
        model_name=settings.embedding_model,
        # 0.0 = not calibrated yet; set it from retrieval_eval.py
        min_score=float(os.getenv("RETRIEVAL_MIN_SCORE", "0.0")),
    )
    retriever.save(settings.index_file)
    print(f"Indexed {len(issues)} issues with {settings.embedding_model}"
          f" -> {settings.index_file}")


if __name__ == "__main__":
    asyncio.run(main())
