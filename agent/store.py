"""SQLite store for the approved content calendar and what got published."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import date

from agent.config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS topics (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    week_id     TEXT NOT NULL,
    publish_on  TEXT NOT NULL,              -- YYYY-MM-DD
    niche       TEXT NOT NULL,
    title       TEXT NOT NULL,
    hook        TEXT NOT NULL,
    angle       TEXT NOT NULL,
    format      TEXT NOT NULL,              -- short | long
    keywords    TEXT NOT NULL DEFAULT '[]',
    status      TEXT NOT NULL DEFAULT 'approved',  -- approved|produced|published|failed
    outputs     TEXT NOT NULL DEFAULT '{}', -- platform -> file path
    error       TEXT
);
CREATE TABLE IF NOT EXISTS posts (
    topic_id    INTEGER NOT NULL REFERENCES topics(id),
    platform    TEXT NOT NULL,
    remote_id   TEXT,
    url         TEXT,
    posted_at   TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (topic_id, platform)
);
CREATE TABLE IF NOT EXISTS pending_approvals (
    thread_id   TEXT PRIMARY KEY,
    created_at  TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT);
"""


@contextmanager
def db():
    conn = sqlite3.connect(settings.db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _row(r: sqlite3.Row) -> dict:
    d = dict(r)
    d["keywords"] = json.loads(d["keywords"])
    d["outputs"] = json.loads(d["outputs"])
    return d


def save_week(week_id: str, niche: str, topics: list[dict]) -> list[int]:
    with db() as c:
        c.execute("DELETE FROM topics WHERE week_id = ? AND status = 'approved'", (week_id,))
        ids = []
        for t in topics:
            cur = c.execute(
                "INSERT INTO topics (week_id, publish_on, niche, title, hook, angle, format, keywords)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (week_id, t["publish_on"], niche, t["title"], t["hook"], t["angle"], t["format"],
                 json.dumps(t.get("keywords", []))),
            )
            ids.append(cur.lastrowid)
        c.execute("INSERT OR REPLACE INTO kv VALUES ('current_niche', ?)", (niche,))
        return ids


def due_topics(on: date) -> list[dict]:
    with db() as c:
        rows = c.execute(
            "SELECT * FROM topics WHERE publish_on <= ? AND status = 'approved' ORDER BY publish_on, id",
            (on.isoformat(),),
        ).fetchall()
        return [_row(r) for r in rows]


def get_topic(topic_id: int) -> dict:
    with db() as c:
        r = c.execute("SELECT * FROM topics WHERE id = ?", (topic_id,)).fetchone()
        if not r:
            raise KeyError(f"topic {topic_id} not found")
        return _row(r)


def list_topics(limit: int = 30) -> list[dict]:
    with db() as c:
        return [_row(r) for r in c.execute("SELECT * FROM topics ORDER BY publish_on DESC, id DESC LIMIT ?", (limit,))]


def update_topic(topic_id: int, **fields) -> None:
    if "outputs" in fields:
        fields["outputs"] = json.dumps(fields["outputs"])
    sets = ", ".join(f"{k} = ?" for k in fields)
    with db() as c:
        c.execute(f"UPDATE topics SET {sets} WHERE id = ?", (*fields.values(), topic_id))


def record_post(topic_id: int, platform: str, remote_id: str | None, url: str | None) -> None:
    with db() as c:
        c.execute("INSERT OR REPLACE INTO posts (topic_id, platform, remote_id, url) VALUES (?,?,?,?)",
                  (topic_id, platform, remote_id, url))


def posted_platforms(topic_id: int) -> set[str]:
    with db() as c:
        return {r["platform"] for r in c.execute("SELECT platform FROM posts WHERE topic_id = ?", (topic_id,))}


def posts_for(topic_id: int) -> list[dict]:
    with db() as c:
        return [dict(r) for r in c.execute(
            "SELECT platform, url, posted_at FROM posts WHERE topic_id = ?", (topic_id,))]


def get_kv(k: str, default: str | None = None) -> str | None:
    with db() as c:
        r = c.execute("SELECT v FROM kv WHERE k = ?", (k,)).fetchone()
        return r["v"] if r else default


def set_kv(k: str, v: str) -> None:
    with db() as c:
        c.execute("INSERT OR REPLACE INTO kv VALUES (?, ?)", (k, v))


def add_pending(thread_id: str) -> None:
    with db() as c:
        c.execute("INSERT OR IGNORE INTO pending_approvals (thread_id) VALUES (?)", (thread_id,))


def remove_pending(thread_id: str) -> None:
    with db() as c:
        c.execute("DELETE FROM pending_approvals WHERE thread_id = ?", (thread_id,))


def latest_pending() -> str | None:
    with db() as c:
        r = c.execute("SELECT thread_id FROM pending_approvals ORDER BY created_at DESC LIMIT 1").fetchone()
        return r["thread_id"] if r else None


def recent_titles(limit: int = 40) -> list[str]:
    """Used so the planner doesn't repeat itself."""
    with db() as c:
        return [r["title"] for r in c.execute("SELECT title FROM topics ORDER BY id DESC LIMIT ?", (limit,))]
