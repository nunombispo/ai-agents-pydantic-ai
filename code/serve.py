# serve.py
"""Run the webhook receiver: uv run --group webhook python serve.py"""
import asyncio

import uvicorn
from dotenv import load_dotenv

from github_client import GitHubClient
from observability import setup_observability
from retrieval_setup import load_retriever
from settings import Settings
from webhook import DeliveryStore, create_app


def main() -> None:
    load_dotenv()
    settings = Settings.from_env()
    if not settings.webhook_secret:
        raise SystemExit("GITHUB_WEBHOOK_SECRET is required")
    setup_observability()
    github = GitHubClient(settings.github_token)
    retriever = asyncio.run(load_retriever(settings, github))
    app = create_app(settings, github, retriever, DeliveryStore())
    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
