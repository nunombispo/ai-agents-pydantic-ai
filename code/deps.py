# deps.py
from dataclasses import dataclass, field

from github_client import GitHubClient
from prompts import STABLE_PROMPT
from retrieval import Retriever


@dataclass
class Deps:
    github: GitHubClient
    repo: str
    retriever: Retriever
    issue_number: int | None = None
    prompt_version: str = STABLE_PROMPT
    seen_issue_numbers: set[int] = field(default_factory=set)
    top_retrieval_score: float | None = None
