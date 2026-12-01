# triage-bot runbook

The short form of chapter 14. Keep it next to the code and change both
in the same pull request.

## 0. Stop it (under a minute)

1. In the deploy directory: `touch KILL_SWITCH`
   (checked before every issue, every model call and every write).
2. Or set `TRIAGE_MODE=off` and restart the service.
3. Confirm: the poller log says `Kill switch is on; stopping.` and new
   records in `triage-log.jsonl` read `"reason": "kill switch"`.

Degrade instead: `TRIAGE_MODE=label-only` keeps classifying and
labelling `needs-triage`, but posts nothing in public.

## 1. Diagnose

    tail -n 50 triage-log.jsonl \
      | jq -c '{issue_number, decision, reason, prompt_version, cost_usd}'
    uv run slo.py
    jq -r 'select(.decision == "escalated") | .reason' triage-log.jsonl \
      | cut -d: -f1 | sort | uniq -c | sort -rn

Every record has a `trace_id`: open it in the tracing backend.

## 2. Roll back (configuration, no deploy)

- Prompt: unset `TRIAGE_CANDIDATE_PROMPT`, or set
  `TRIAGE_STABLE_PROMPT` to the previous version.
- Model: set `TRIAGE_MODEL` / `TRIAGE_FIRST_PASS_MODEL` back.
- Embeddings: set `EMBEDDING_MODEL` back and restore the old index.
- Code: redeploy the previous tag (`uv.lock` pins everything).

Then `rm KILL_SWITCH` and watch the next decisions.

## 3. Clean up

- Bad comments: find them by the hidden marker, edit or delete.
  `migrate_comments.py` is the pattern for bulk edits (dry run unless
  `--apply`).
- Wrong labels: the log lists every label the bot applied.
- Pending approvals: `uv run review.py`; deny anything from the
  incident window you have not checked.
- The `needs-triage` queue: name who works through it.

## Alerts

| Alert       | Example threshold          | First move                       |
|-------------|----------------------------|----------------------------------|
| Error rate  | > 2% over 7 days           | provider status, GitHub token    |
| Escalations | > 35%                      | group by reason (command above)  |
| Corrections | > 10%                      | compare prompt versions          |
| p95 cost    | > $0.04 per issue          | `budget:` escalations, traces    |
| Canary      | verdict `rollback`         | unset the candidate              |
| Silence     | no records for 24 h        | cron, service, kill switch       |
| Approvals   | pending > 24 h             | review queue owner               |
| Token       | 14 days before expiry, 401 | rotate `GITHUB_TOKEN`            |

## After

Postmortem within two working days (template in chapter 14). Every
model-caused incident adds an eval case; every runbook gap changes
this file.
