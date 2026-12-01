# Production AI Agents with Pydantic AI — companion code

Companion repository for the book *Production AI Agents with Pydantic AI*.

- `code/` — the finished triage bot (tests, evals, observability, canary, runbook)
- `code/checkpoints/ch03/` — the deliberately bad first version from Chapters 2–3

Issue fixtures live in the separate repo [`nunombispo/triage-lab`](https://github.com/nunombispo/triage-lab).

## Quick start

```bash
cd code
uv sync --group dev
cp .env.example .env   # then fill in keys
uv run pytest          # offline, no API keys
```

Chapters 2–3 bootstrap:

```bash
cd code/checkpoints/ch03
uv sync
cp .env.example .env
uv run classify.py
```

Python 3.11+ (pinned 3.12) and Pydantic AI 2.77.0.
