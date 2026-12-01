# webhook.py
"""GitHub webhook receiver (chapter 13). Replaces cron and .last_run."""
import hashlib
import hmac
import sqlite3
from pathlib import Path


def verify_signature(secret: str, body: bytes, header: str | None) -> bool:
    """Check X-Hub-Signature-256 before trusting a single byte."""
    if not header or not header.startswith("sha256="):
        return False
    expected = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header.removeprefix("sha256="))


class DeliveryStore:
    """Remembers X-GitHub-Delivery ids so a redelivery is a no-op."""

    def __init__(self, path: Path | str = "deliveries.db") -> None:
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS deliveries ("
            " id TEXT PRIMARY KEY,"
            " received_at TEXT DEFAULT CURRENT_TIMESTAMP)"
        )
        self.db.commit()

    def first_time(self, delivery_id: str) -> bool:
        """Atomically claim a delivery. False if we have seen it."""
        try:
            with self.db:
                self.db.execute(
                    "INSERT INTO deliveries (id) VALUES (?)", (delivery_id,)
                )
            return True
        except sqlite3.IntegrityError:
            return False


def issue_to_triage(event: str, payload: dict) -> dict | None:
    """Only newly opened issues are work; everything else is ignored."""
    if event != "issues" or payload.get("action") != "opened":
        return None
    issue = payload["issue"]
    if "pull_request" in issue:
        return None
    return issue


def create_app(settings, github, retriever, store: DeliveryStore):
    from fastapi import BackgroundTasks, FastAPI, Header, Request, Response

    from triage import record_failure, triage_issue

    app = FastAPI()

    async def triage_in_background(issue: dict) -> None:
        try:
            await triage_issue(issue, github=github, retriever=retriever,
                               settings=settings)
        except Exception as exc:  # nobody awaits a background task
            record_failure(issue, exc, github, settings)

    @app.post("/webhook")
    async def receive(
        request: Request,
        background: BackgroundTasks,
        x_github_event: str = Header(...),
        x_github_delivery: str = Header(...),
        x_hub_signature_256: str | None = Header(None),
    ) -> Response:
        body = await request.body()
        if not verify_signature(settings.webhook_secret, body,
                                x_hub_signature_256):
            return Response(status_code=401)
        if not store.first_time(x_github_delivery):
            return Response(status_code=200)  # redelivery: already done
        issue = issue_to_triage(x_github_event, await request.json())
        if issue is not None:
            background.add_task(triage_in_background, issue)
        return Response(status_code=202)

    return app
