# tests/test_rollout.py
import hashlib
import hmac
import json

from fastapi.testclient import TestClient

from models import IssueClassification
from record import TriageRecord
from rollout import bucket, choose_prompt
from slo import Stats, breaches, canary_verdict, compute
from tests.fakes import FakeGitHubClient, FakeRetriever, make_settings
from webhook import DeliveryStore, create_app, verify_signature


def test_buckets_are_sticky_and_roughly_uniform():
    assert bucket(42) == bucket(42)
    share = sum(
        choose_prompt(n, "v3", "v4", canary_percent=10) == "v4"
        for n in range(1, 5001)
    ) / 5000
    assert 0.08 < share < 0.12


def test_no_candidate_means_everyone_gets_stable():
    assert {choose_prompt(n, "v3", None, 50) for n in range(100)} == {"v3"}


def rec(n, decision, label="bug", version="v3", cost="0.01"):
    return TriageRecord(
        issue_number=n, decision=decision, reason="test",
        prompt_version=version, model="m", cost_usd=cost,
        classification=IssueClassification(
            label=label, confidence=0.9, rationale="x"),
    )


def test_correction_rate_counts_human_relabels():
    records = [rec(1, "commented"), rec(2, "commented"),
               rec(3, "escalated")]
    stats = compute(records, current_labels={1: ["bug"], 2: ["question"]})
    assert stats.correction_rate == 0.5
    assert round(stats.escalation_rate, 2) == 0.33


def test_canary_verdicts():
    stable = Stats(100, 0.20, 0.05, 0.0, 0.01)
    assert canary_verdict(stable, Stats(5, 0.9, 0.9, 0, 0)) == "wait"
    assert canary_verdict(stable, Stats(30, 0.22, 0.06, 0, 0.01)) == "promote"
    assert canary_verdict(stable, Stats(30, 0.40, 0.05, 0, 0.01)) == "rollback"
    assert breaches(Stats(30, 0.2, 0.05, 0.5, 0.01)) == ["error rate 50%"]


def sign(secret: str, body: bytes) -> str:
    return "sha256=" + hmac.new(secret.encode(), body,
                                hashlib.sha256).hexdigest()


def test_signature_check():
    body = b'{"action": "opened"}'
    assert verify_signature("s3cret", body, sign("s3cret", body))
    assert not verify_signature("s3cret", body, sign("wrong", body))
    assert not verify_signature("s3cret", body, None)


def test_webhook_is_idempotent_per_delivery(tmp_path):
    settings = make_settings(tmp_path, webhook_secret="s3cret",
                             mode="off")  # killed: no model call needed
    store = DeliveryStore(tmp_path / "deliveries.db")
    app = create_app(settings, FakeGitHubClient(), FakeRetriever(), store)
    client = TestClient(app)
    body = json.dumps({"action": "opened", "issue": {
        "number": 5, "title": "t", "body": "b", "user": {"login": "x"},
    }}).encode()
    headers = {"X-GitHub-Event": "issues", "X-GitHub-Delivery": "abc-1",
               "X-Hub-Signature-256": sign("s3cret", body)}

    first = client.post("/webhook", content=body, headers=headers)
    second = client.post("/webhook", content=body, headers=headers)
    forged = client.post("/webhook", content=body,
                         headers={**headers, "X-GitHub-Delivery": "abc-2",
                                  "X-Hub-Signature-256": "sha256=00"})
    assert (first.status_code, second.status_code) == (202, 200)
    assert forged.status_code == 401
