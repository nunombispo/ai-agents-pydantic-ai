# triage.py
"""One issue in, one decision out. Shared by poll.py and webhook.py."""
import time
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone

from opentelemetry import trace
from pydantic_ai import DeferredToolRequests, UsageLimits
from pydantic_ai.exceptions import UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai.usage import RunUsage

from agent import agent
from approvals import park
from comment import find_bot_comment, format_comment
from deps import Deps
from models import IssueClassification
from moderation import moderation_tools
from record import TriageRecord, append_record, load_records
from rollout import choose_prompt, needs_second_opinion
from security import wrap_untrusted_issue
from settings import Settings

ESCALATION_LABEL = "needs-triage"
tracer = trace.get_tracer("triage-bot")


def usage_limits(settings: Settings) -> UsageLimits:
    return UsageLimits(
        request_limit=6,          # the default is 50: far too many
        tool_calls_limit=5,
        cost_limit=settings.max_cost_per_issue,
    )


def reporter_over_limit(reporter: str | None, settings: Settings) -> bool:
    if reporter is None:
        return False
    since = datetime.now(timezone.utc) - timedelta(days=1)
    recent = [
        r for r in load_records(settings.log_file)
        if r.reporter == reporter and r.at >= since
        and r.decision in ("commented", "escalated")
    ]
    return len(recent) >= settings.max_issues_per_reporter_per_day


async def classify(
    prompt: str, deps: Deps, settings: Settings,
    toolsets: Sequence[AbstractToolset] = (moderation_tools,),
) -> tuple[IssueClassification | DeferredToolRequests, RunUsage, str, list]:
    """Cheap model first when configured, strong model when unsure."""
    usage = RunUsage()
    run_kwargs = dict(
        deps=deps,
        usage=usage,
        usage_limits=usage_limits(settings),
        toolsets=list(toolsets),
    )
    if settings.triage_model:
        first = await agent.run(prompt, model=settings.triage_model,
                                **run_kwargs)
        if isinstance(first.output, DeferredToolRequests) or not (
            needs_second_opinion(first.output, settings.confidence_floor)
        ):
            return (first.output, usage, model_name(settings.triage_model),
                    first.all_messages())
    result = await agent.run(prompt, model=settings.model, **run_kwargs)
    return (result.output, usage, model_name(settings.model),
            result.all_messages())


def model_name(model) -> str:
    """'anthropic:claude-haiku-4-5' or a Model instance (in tests)."""
    return model if isinstance(model, str) else model.model_name


def _trace_id() -> str | None:
    ctx = trace.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x") if ctx.is_valid else None


async def triage_issue(
    issue: dict, *, github, retriever, settings: Settings,
    prompt_version: str | None = None, publish: bool = True,
) -> TriageRecord:
    number = issue["number"]
    reporter = (issue.get("user") or {}).get("login")
    version = prompt_version or choose_prompt(
        number, settings.stable_prompt, settings.candidate_prompt,
        settings.canary_percent,
    )
    base = dict(issue_number=number, reporter=reporter,
                prompt_version=version, model=model_name(settings.model))

    with tracer.start_as_current_span("triage_issue") as span:
        span.set_attribute("triage.issue_number", number)
        span.set_attribute("triage.prompt_version", version)
        base["trace_id"] = _trace_id()

        if settings.killed():
            return TriageRecord(**base, decision="skipped",
                                reason="kill switch")
        if publish and find_bot_comment(
            github.list_comments(settings.repo, number)
        ):
            return TriageRecord(**base, decision="skipped",
                                reason="already triaged")
        if publish and reporter_over_limit(reporter, settings):
            github.add_labels(settings.repo, number, [ESCALATION_LABEL])
            record = TriageRecord(**base, decision="escalated",
                                  reason="reporter rate limit")
            append_record(record, settings.log_file)
            return record

        deps = Deps(github=github, repo=settings.repo,
                    retriever=retriever, issue_number=number,
                    prompt_version=version)
        prompt = wrap_untrusted_issue(issue["title"], issue.get("body"))
        started = time.perf_counter()
        try:
            output, usage, model, messages = await classify(
                prompt, deps, settings
            )
        except UsageLimitExceeded as exc:
            record = TriageRecord(**base, decision="escalated",
                                  reason=f"budget: {exc}")
        except UnexpectedModelBehavior as exc:
            record = TriageRecord(**base, decision="escalated",
                                  reason=f"model: {exc}")
        else:
            record = decide(output, usage, model, messages, deps,
                            settings, base, publish)
        record.duration_s = round(time.perf_counter() - started, 3)
        record.top_retrieval_score = deps.top_retrieval_score

        span.set_attribute("triage.decision", record.decision)
        span.set_attribute("triage.cost_usd", float(record.cost_usd or 0))
        if record.classification:
            span.set_attribute("triage.label", record.classification.label)
            span.set_attribute("triage.confidence",
                               record.classification.confidence)
        if deps.top_retrieval_score is not None:
            span.set_attribute("triage.top_retrieval_score",
                               deps.top_retrieval_score)

        if publish:
            act(record, github, settings)
            append_record(record, settings.log_file)
        return record


def decide(output, usage, model, messages, deps, settings, base,
           publish) -> TriageRecord:
    stats = dict(
        model=model,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_tokens=usage.cache_read_tokens,
        requests=usage.requests,
        tool_calls=usage.tool_calls,
        cost_usd=usage.cost,
    )
    base = {**base, **stats}
    if isinstance(output, DeferredToolRequests):
        if publish:
            park(deps.issue_number, deps.prompt_version, output, messages)
        names = ", ".join(c.tool_name for c in output.approvals)
        return TriageRecord(**base, decision="escalated",
                            reason=f"approval requested: {names}")
    if settings.mode == "label-only":
        return TriageRecord(**base, decision="escalated",
                            reason="label-only mode",
                            classification=output)
    if output.confidence < settings.confidence_floor:
        return TriageRecord(**base, decision="escalated",
                            reason="low confidence",
                            classification=output)
    return TriageRecord(**base, decision="commented", reason="confident",
                        classification=output)


def act(record: TriageRecord, github, settings: Settings) -> None:
    if settings.killed():  # re-check: a run can outlive the switch
        record.decision, record.reason = "skipped", "kill switch"
        return
    number = record.issue_number
    if record.decision == "commented":
        body = format_comment(record.classification, record.prompt_version)
        github.post_comment(settings.repo, number, body)
        # the label is what a maintainer corrects (chapter 13 counts it)
        github.add_labels(settings.repo, number,
                          [record.classification.label])
    elif record.decision == "escalated":
        github.add_labels(settings.repo, number, [ESCALATION_LABEL])


def record_failure(issue: dict, exc: Exception, github,
                   settings: Settings) -> None:
    """A poison issue must not vanish: log it and flag it for a human."""
    append_record(TriageRecord(
        issue_number=issue["number"], decision="error",
        reason=repr(exc)[:200], model=model_name(settings.model),
        prompt_version=settings.stable_prompt,
    ), settings.log_file)
    try:  # best effort: GitHub may be the thing that is failing
        github.add_labels(settings.repo, issue["number"],
                          [ESCALATION_LABEL])
    except Exception:
        pass
