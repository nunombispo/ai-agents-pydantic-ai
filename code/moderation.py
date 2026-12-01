# moderation.py
"""Write tools. They exist only in the deployed pipeline, behind approval."""
from pydantic_ai import FunctionToolset, RunContext

from deps import Deps

moderation_tools = FunctionToolset[Deps](requires_approval=True)


@moderation_tools.tool
def close_as_spam(ctx: RunContext[Deps], reason: str) -> str:
    """Label the issue `spam` and close it. A maintainer must approve."""
    assert ctx.deps.issue_number is not None
    ctx.deps.github.add_labels(ctx.deps.repo, ctx.deps.issue_number,
                               ["spam"])
    ctx.deps.github.close_issue(ctx.deps.repo, ctx.deps.issue_number)
    return f"closed #{ctx.deps.issue_number} as spam"
