# tests/test_observability.py
import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from pydantic_ai import Agent, InstrumentationSettings
from pydantic_ai.models.function import FunctionModel

from agent import agent
from tests.fakes import (
    FakeGitHubClient,
    FakeRetriever,
    answer,
    make_issue,
    make_settings,
)
from triage import triage_issue

SECRET = "my-private-api-key-pasted-by-mistake"


@pytest.fixture
def spans():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)  # first call wins per process
    Agent.instrument_all(InstrumentationSettings(
        tracer_provider=provider, include_content=False,
    ))
    yield exporter
    Agent.instrument_all(False)


async def test_one_trace_per_issue_with_the_fields_on_call_needs(
    spans, tmp_path
):
    def confident(messages, info):
        return answer(info, label="bug", confidence=0.9, rationale="x")

    issue = make_issue(51, body=f"Crash. My key is {SECRET}")
    with agent.override(model=FunctionModel(confident)):
        record = await triage_issue(
            issue, github=FakeGitHubClient(),
            retriever=FakeRetriever(top_score=0.82),
            settings=make_settings(tmp_path),
        )

    finished = spans.get_finished_spans()
    root = next(s for s in finished if s.name == "triage_issue")
    assert root.attributes["triage.decision"] == "commented"
    assert root.attributes["triage.prompt_version"] == "v3"
    assert record.trace_id == format(root.context.trace_id, "032x")

    agent_spans = [s for s in finished if s is not root]
    assert agent_spans, "the agent run should be traced"
    assert all(s.context.trace_id == root.context.trace_id
               for s in agent_spans)
    dumped = str([dict(s.attributes) for s in finished])
    assert SECRET not in dumped  # include_content=False did its job
