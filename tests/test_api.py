"""HTTP contract tests use a deterministic stub and an isolated SQLite file."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from fastapi.testclient import TestClient

from router.app import create_app
from router.labels import INTENTS
from router.store import Conflict, Store

TICKETS = "/api/tickets"
EXAMPLE = "我想补一张上周的发票"
UNSURE = "刚才说的问题有进展了吗"
KEY = {"Idempotency-Key": "demo:v1-1"}


class Stub:
    mode = "cascade"
    version = "test"
    thresholds = {"early": 0.975, "fallback": 0.92}

    def __init__(self):
        self.calls = 0

    def classify(self, raw):
        self.calls += 1
        code = "i" if "发票" in raw else "x"
        return {
            "version": self.version,
            "label": code,
            "title": INTENTS[code].title,
            "queue": INTENTS[code].queue,
            "action": "route" if code == "i" else "review",
            "confidence": 0.98,
            "reason": "example",
            "threshold": 0.92,
            "path": ["student", "teacher"],
            "top3": [],
        }


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(Stub(), tmp_path / "qa.sqlite")) as session:
        yield session


def test_health_and_workbench(client):
    assert client.get("/health").json() == {"status": "ok", "mode": "cascade", "version": "test"}
    meta = client.get("/api/meta").json()
    assert len(meta["intents"]) == 13
    assert meta["intents"]["x"]["queue"] == "人工复核"
    index = client.get("/")
    assert "工单分流台" in index.text and index.headers["cache-control"] == "no-store"
    assert "frame-ancestors 'none'" in index.headers["content-security-policy"]
    for asset in ["app.js", "style.css", "mark.svg"]:
        assert client.get("/static/" + asset).status_code == 200
    assert client.get("/api/report").json()["n"] == 800
    assert client.get("/runs/bundle/policy.json").status_code == 404
    assert client.get("/local/tickets.sqlite").status_code == 404


def test_preview_writes_nothing(client):
    prediction = client.post("/api/predict", json={"text": EXAMPLE}).json()
    assert prediction["queue"] == "发票服务组"
    assert client.get(TICKETS).json()["total"] == 0


@pytest.mark.parametrize(
    "text", [None, False, 42, [], "", " ", "\n\t", "🛴？!", "123", "a" * 501, "13800000000"]
)
def test_invalid_messages_never_become_tickets(client, text):
    assert client.post(TICKETS, json={"text": text}).status_code == 422
    assert client.get(TICKETS).json()["total"] == 0


def test_bad_requests_do_not_echo_submitted_data(client):
    response = client.post(TICKETS, json={"text": EXAMPLE, "extra": "private-field"})
    assert response.status_code == 422 and "private-field" not in response.text
    response = client.post(TICKETS, json={"text": EXAMPLE}, headers={"Idempotency-Key": "bad key"})
    assert response.status_code == 422 and "bad key" not in response.text
    assert client.post(TICKETS, json={"text": "字" * 500}).status_code == 200


def test_reject_other_sites(client):
    msg = {"text": EXAMPLE}
    assert client.get("/health", headers={"Host": "example.org"}).status_code == 400
    for site in ["null", "https://example.org", "http://localhost:7001"]:
        assert client.post(TICKETS, json=msg, headers={"Origin": site}).status_code == 403
    assert client.get(TICKETS).json()["total"] == 0
    assert client.post(TICKETS, json=msg, headers={"Origin": "http://testserver"}).is_success


def test_idempotent_retry_and_restart(tmp_path):
    path = tmp_path / "state.sqlite"
    engine = Stub()
    with TestClient(create_app(engine, path)) as client:
        message = "请补开发票，电话 13800000000，联系 demo@example.org"
        t = client.post(TICKETS, json={"text": message}, headers=KEY).json()
        assert t["state"] == "routed" and t["final_label"] == "i"
        assert "13800000000" not in t["text"] and "demo@" not in t["text"]
        assert "request_key" not in t and "fingerprint" not in t
        assert client.post(TICKETS, json={"text": "  " + message}, headers=KEY).json() == t
        changed = message.replace("13800000000", "13800000001")
        assert client.post(TICKETS, json={"text": changed}, headers=KEY).status_code == 409
        assert engine.calls == 1
    with TestClient(create_app(engine, path)) as client:
        assert client.get(TICKETS).json()["items"] == [t]
        assert client.post(TICKETS, json={"text": message}, headers=KEY).json() == t
        assert engine.calls == 1


@pytest.mark.parametrize(
    ("text", "label", "queue"), [(UNSURE, "x", "综合人工组"), (EXAMPLE, "p", "价格权益组")]
)
def test_review_preserves_suggestion_and_is_final(client, text, label, queue):
    t = client.post(TICKETS, json={"text": text}, headers=KEY).json()
    path = f"{TICKETS}/{t['id']}/review"
    change = {"revision": 0, "label": label}
    assert client.post(path, json={**change, "revision": 5}).status_code == 409
    res = client.post(path, json=change)
    assert res.status_code == 200
    updated = res.json()
    assert updated["state"] == "reviewed" and updated["reviewed_at"]
    assert updated["prediction"] == t["prediction"] and updated["revision"] == 1
    assert updated["queue"] == queue and updated["final_title"] == INTENTS[label].title
    assert client.post(path, json=change).status_code == 409
    assert client.post(path, json={**change, "revision": 1}).status_code == 409
    assert client.post(TICKETS, json={"text": text}, headers=KEY).json() == updated
    assert client.get(TICKETS, params={"state": "reviewed"}).json()["items"] == [updated]


@pytest.mark.parametrize(
    "bad", [{"revision": -1}, {"label": "fake"}, {"revision": True}, {"revision": "1"}]
)
def test_review_validation(client, bad):
    path = TICKETS + "/missing/review"
    correct = {"revision": 0, "label": "c"}
    assert client.post(path, json=correct).status_code == 404
    assert client.post(path, json={**correct, **bad}).status_code == 422


def test_counts_filters_and_order(client):
    tickets = [client.post(TICKETS, json={"text": s}).json() for s in [EXAMPLE, UNSURE, EXAMPLE]]
    assert len({t["id"] for t in tickets}) == 3
    page = client.get(TICKETS, params={"limit": 1, "offset": 1, "state": "routed"}).json()
    assert page["items"] == [tickets[0]] and page["total"] == 2
    assert page["counts"] == {"all": 3, "routed": 2, "review": 1, "reviewed": 0}
    for params in [{"offset": -1}, {"limit": 101}, {"limit": 0}, {"state": "bad"}]:
        assert client.get(TICKETS, params=params).status_code == 422


def test_concurrent_inserts_and_conflicting_content(tmp_path):
    store = Store(tmp_path / "race.sqlite")
    pred = Stub().classify(EXAMPLE)
    barrier = Barrier(8)

    def insert(text):
        barrier.wait(timeout=10)
        try:
            return store.add("key", text, pred)["id"]
        except Conflict:
            return "conflict"

    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(insert, [EXAMPLE, EXAMPLE + "！"] * 4))
    assert ids.count("conflict") == 4
    assert len(set(ids)) == 2 and store.page()["total"] == 1


def test_concurrent_review_only_one_winner(tmp_path):
    store = Store(tmp_path / "race.sqlite")
    ticket = store.add("key", UNSURE, Stub().classify(UNSURE))
    barrier = Barrier(6)

    def review(code):
        barrier.wait(timeout=10)
        try:
            return store.review(ticket["id"], 0, code)["final_label"]
        except Conflict:
            return None

    with ThreadPoolExecutor(max_workers=6) as pool:
        winners = list(filter(None, pool.map(review, "sdecfr")))
    assert winners == [store.page()["items"][0]["final_label"]]
