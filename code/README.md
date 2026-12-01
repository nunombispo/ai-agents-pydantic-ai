# triage-bot

Companion code for *Production AI Agents with Pydantic AI*. A Pydantic AI
agent that triages new GitHub issues: it classifies them, looks up
similar closed issues, comments when it is confident, escalates to a
human when it is not, and asks before it closes anything.

Python 3.11+ and Pydantic AI 2.77.0. Dependencies are locked in
`uv.lock`.

## Tests (offline, no keys)

```bash
uv sync --group dev
uv run pytest
```

## Run it

```bash
cp .env.example .env        # fill in ANTHROPIC_API_KEY, VOYAGE_API_KEY,
                            # GITHUB_REPO and a fine-grained GITHUB_TOKEN
uv run classify.py          # classify the fixture repo's closed issues
uv run build_index.py       # build the embedding index (chapter 5)
uv run poll.py              # triage new issues once (cron: crontab.example)
uv run slo.py               # quality SLOs and canary verdict (chapter 13)
uv run review.py            # approval requests waiting for a human
uv run python -m evals.run_evals                       # eval gate
uv run python -m evals.run_evals --suite adversarial   # injection checks
uv run --group webhook python serve.py                 # webhook receiver
```

Stop it: `touch KILL_SWITCH`. Everything else is in `RUNBOOK.md`.

## Layout

| Path | Chapter | What |
|---|---|---|
| `checkpoints/ch03/` | 2-3 | The deliberately bad first version |
| `agent.py`, `deps.py`, `models.py` | 2, 4, 6 | The agent, its dependencies and output contract |
| `github_client.py`, `fetch_issues.py` | 2, 4 | GitHub REST client |
| `retrieval.py`, `build_index.py`, `retrieval_eval.py` | 5 | Hybrid embedding search and its golden-set check |
| `prompts.py`, `comment.py`, `record.py`, `migrate_comments.py` | 6 | Versioned prompts, comment marker, decision records |
| `security.py` | 7 | Untrusted-input wrapping and output sanitizing |
| `tests/` | 8 | The offline test suite |
| `evals/` | 9 | pydantic-evals datasets, evaluators and the gate |
| `observability.py` | 10 | Logfire / OpenTelemetry setup |
| `triage.py` | 6-12 | One issue in, one decision out |
| `moderation.py`, `approvals.py`, `review.py`, `settings.py` | 12 | Approval-gated write tool, modes, kill switch |
| `rollout.py`, `slo.py`, `webhook.py`, `serve.py` | 13 | Canary, quality SLOs, webhook receiver |
| `RUNBOOK.md` | 14 | What to do at 2am |

Fixtures in `fixtures/issues.json`, `classification.json` and
`retrieval.json` come from
[triage-lab](https://github.com/nunombispo/triage-lab).
`fixtures/adversarial.json` was written for the book.
