# agent.py
from pydantic_ai import Agent
from pydantic_ai.capabilities import RetryOnModelErrors

from models import IssueClassification

INSTRUCTIONS = """\
You are an open-source issue classifier. Given a GitHub issue title \
and body, classify it into exactly one of these categories:

- bug: reports unexpected behavior or a clear defect
- feature-request: asks for new functionality or a change in behavior
- question: asks how to do something or seeks clarification
- duplicate: the same issue already exists (use only when certain)
- spam: irrelevant, automated, or off-topic content

Return your confidence as a float between 0.0 and 1.0. Return your \
rationale in one or two sentences explaining what signals drove the \
classification."""

agent = Agent(
    "anthropic:claude-sonnet-4-6",
    output_type=IssueClassification,
    instructions=INSTRUCTIONS,
    capabilities=[RetryOnModelErrors(max_attempts=4)],
)
