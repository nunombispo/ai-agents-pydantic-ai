# observability.py
import os

import logfire

PROMPT_CONTENT_ENV = "TRIAGE_TRACE_CONTENT"


def setup_observability(service_version: str = "1.0.0") -> None:
    """Send traces to Logfire, or to any OTLP backend via OTEL_* vars.

    With neither LOGFIRE_TOKEN nor OTEL_EXPORTER_OTLP_ENDPOINT set,
    spans are created and dropped, and the bot runs exactly the same.
    """
    logfire.configure(
        service_name="triage-bot",
        service_version=service_version,
        environment=os.getenv("TRIAGE_ENV", "dev"),
        send_to_logfire="if-token-present",
        console=False,
    )
    # Issue text is public, but it is also attacker-controlled and may
    # carry personal data. Keep prompts and completions out of traces
    # unless someone opts in while debugging.
    include_content = os.getenv(PROMPT_CONTENT_ENV) == "1"
    logfire.instrument_pydantic_ai(include_content=include_content)
