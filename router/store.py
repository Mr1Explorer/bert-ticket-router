"""Small, local ticket store. Text never leaves SQLite except through local APIs."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from router.labels import INTENTS, REVIEW
from router.normalize import clean


class Conflict(Exception):
    pass


class Missing(Exception):
    pass


def now():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def fingerprint(raw):
    return hashlib.sha256(raw.strip().encode("utf-8")).hexdigest()


def public(row):
    obj = dict(row)
    del obj["request_key"], obj["fingerprint"]
    obj["prediction"] = json.loads(obj["prediction"])
    if obj["final_label"]:
        obj["final_title"] = INTENTS[obj["final_label"]].title
    else:
        obj["final_title"] = None
    return obj


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS ticket(
                    id TEXT PRIMARY KEY,
                    request_key TEXT UNIQUE NOT NULL,
                    fingerprint TEXT NOT NULL,
                    text TEXT NOT NULL,
                    prediction TEXT NOT NULL,
                    state TEXT NOT NULL CHECK(state IN ('routed','review','reviewed')),
                    final_label TEXT,
                    queue TEXT NOT NULL,
                    revision INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    reviewed_at TEXT
                );
                CREATE INDEX IF NOT EXISTS state_created ON ticket(state,created_at);
            """)

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=8)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def check_request(row, raw):
        if row["fingerprint"] != fingerprint(raw):
            raise Conflict("同一个请求编号不能用于不同内容。")
        return public(row)

    def lookup(self, key, raw):
        with self.connection() as db:
            row = db.execute("SELECT * FROM ticket WHERE request_key=?", (key,)).fetchone()
            return self.check_request(row, raw) if row else None

    def add(self, key, raw, pred):
        auto = pred["action"] == "route"
        fields = (
            uuid4().hex,
            key,
            fingerprint(raw),
            clean(raw),
            json.dumps(pred, ensure_ascii=False),
            "routed" if auto else "review",
            pred["label"] if auto else None,
            pred["queue"],
            now(),
        )
        with self.connection() as db:
            # Concurrent retries race at this UNIQUE constraint. Re-read the winner
            # and compare payload digests before returning any ticket data.
            db.execute(
                """INSERT INTO ticket
                       (id,request_key,fingerprint,text,prediction,state,final_label,queue,created_at)
                       VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(request_key) DO NOTHING""",
                fields,
            )
            row = db.execute("SELECT * FROM ticket WHERE request_key=?", (key,)).fetchone()
            return self.check_request(row, raw)

    def page(self, state="all", limit=30, offset=0):
        condition = "" if state == "all" else "WHERE state=?"
        params = () if state == "all" else (state,)
        with self.connection() as db:
            db.execute("BEGIN")
            rows = db.execute(
                f"SELECT * FROM ticket {condition} ORDER BY rowid DESC LIMIT ? OFFSET ?",
                (*params, limit, offset),
            ).fetchall()
            counts = {"routed": 0, "review": 0, "reviewed": 0}
            counts.update(dict(db.execute("SELECT state,COUNT(*) FROM ticket GROUP BY state")))
        counts["all"] = sum(counts.values())
        return {"items": [public(r) for r in rows], "counts": counts, "total": counts[state]}

    def review(self, ticket_id, revision, label):
        queue = INTENTS[label].queue if label != REVIEW else "综合人工组"
        with self.connection() as db:
            changed = db.execute(
                """UPDATE ticket SET state='reviewed',final_label=?,queue=?,
                       revision=revision+1,reviewed_at=?
                       WHERE id=? AND revision=? AND state IN ('review','routed')""",
                (label, queue, now(), ticket_id, revision),
            ).rowcount
            row = db.execute("SELECT * FROM ticket WHERE id=?", (ticket_id,)).fetchone()
            if not row:
                raise Missing("找不到该工单。")
            if changed != 1:
                raise Conflict("这张工单已经被处理，请刷新后查看。")
            return public(row)
