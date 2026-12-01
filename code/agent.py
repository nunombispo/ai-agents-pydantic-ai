# agent.py
from pydantic_ai import Agent, DeferredToolRequests, ModelRetry, RunContext
from pydantic_ai.capabilities import RetryOnModelErrors

from deps import Deps
from models import IssueClassification
from prompts import render_instructions
from retrieval import RelatedIssue

MODEL = "anthropic:claude-sonnet-4-6"

agent = Agent(
    MODEL,
    name="triage",
    deps_type=Deps,
    # DeferredToolRequests: a run may pause for approval (chapter 12)
    output_type=[IssueClassification, DeferredToolRequests],
    instructions=render_instructions,
    retries={"output": 2, "tools": 1},
    tool_timeout=15.0,
    capabilities=[RetryOnModelErrors(max_attempts=3, max_delay=20.0)],
    defer_model_check=True,  # no API key needed until a real run
)


@agent.tool
async def look_up_related_issues(
    ctx: RunContext[Deps], query: str
) -> list[RelatedIssue]:
    """Find closed issues in this repository similar to `query`.

    Each result has a number, a title and a similarity score (None when
    the search backend cannot score). An empty list means nothing
    similar enough was found.
    """
    hits = [
        hit for hit in await ctx.deps.retriever.search(query, k=6)
        if hit.number != ctx.deps.issue_number  # never the issue itself
    ][:5]
    ctx.deps.top_retrieval_score = ctx.deps.retriever.last_top_score
    ctx.deps.seen_issue_numbers.update(hit.number for hit in hits)
    return hits


@agent.tool
def list_repo_labels(ctx: RunContext[Deps]) -> list[dict]:
    """List the labels this repository uses, with their descriptions."""
    return ctx.deps.github.list_labels(ctx.deps.repo)


@agent.tool
def get_linked_pull_requests(ctx: RunContext[Deps]) -> list[dict]:
    """Pull requests that reference the issue being triaged."""
    if ctx.deps.issue_number is None:
        return []
    return ctx.deps.github.get_linked_pull_requests(
        ctx.deps.repo, ctx.deps.issue_number
    )


@agent.output_validator
def duplicate_must_cite_a_real_issue(
    ctx: RunContext[Deps], output: IssueClassification
) -> IssueClassification:
    if not isinstance(output, IssueClassification):
        return output  # a run parked for approval (chapter 12)
    if output.label != "duplicate":
        return output.model_copy(update={"duplicate_of": None})
    if output.duplicate_of is None:
        raise ModelRetry(
            "label is 'duplicate' but duplicate_of is empty. Call "
            "look_up_related_issues and cite the original, or pick "
            "another label."
        )
    if output.duplicate_of not in ctx.deps.seen_issue_numbers:
        raise ModelRetry(
            f"#{output.duplicate_of} was not returned by "
            "look_up_related_issues in this run. Cite a number it "
            "returned, or pick another label."
        )
    return output
