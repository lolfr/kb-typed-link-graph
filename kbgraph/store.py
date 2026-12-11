"""SQLite storage for the corpus and the typed-link graph.

Design rules carried over from the original service:

* Articles are never modified by the graph pipeline. The only code path that
  writes to ``articles`` is :func:`load_corpus` (an explicit import step).
* Links and routes live in their own tables.
* Every write to ``links`` goes through :func:`upsert_links` or
  :func:`purge_links`, which append an event to ``links_history`` in the same
  transaction. Nothing else writes to ``links``; history therefore cannot be
  bypassed by a new caller.
"""
from __future__ import annotations

import json
import sqlite3
import time
import unicodedata
import uuid as uuidlib

from .validate import LINK_KINDS, ROUTE_STATUSES

SCHEMA = """
CREATE TABLE IF NOT EXISTS articles(
  id          INTEGER PRIMARY KEY,
  title       TEXT NOT NULL,
  tags        TEXT NOT NULL DEFAULT '[]',   -- JSON array
  body        TEXT NOT NULL DEFAULT '',
  updated_at  REAL NOT NULL                 -- unix time
);

CREATE TABLE IF NOT EXISTS links(
  id          INTEGER PRIMARY KEY,
  src_id      INTEGER NOT NULL REFERENCES articles(id),
  dst_id      INTEGER NOT NULL REFERENCES articles(id),
  kind        TEXT NOT NULL,
  strength    REAL NOT NULL,
  rationale   TEXT NOT NULL DEFAULT '',
  model_label TEXT NOT NULL DEFAULT '',
  status      TEXT NOT NULL DEFAULT 'auto', -- 'auto' links are eligible for purge
  created_at  REAL NOT NULL,
  UNIQUE(src_id, dst_id, kind),
  CHECK(src_id <> dst_id)
);

-- Append-only audit trail: created / modified (before+after) / purged.
CREATE TABLE IF NOT EXISTS links_history(
  id             INTEGER PRIMARY KEY,
  src_id         INTEGER NOT NULL,
  dst_id         INTEGER NOT NULL,
  kind           TEXT NOT NULL,
  event          TEXT NOT NULL CHECK(event IN ('created','modified','purged')),
  old_strength   REAL, new_strength REAL,
  old_model      TEXT, new_model    TEXT,
  old_rationale  TEXT, new_rationale TEXT,
  at             REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_hist_pair ON links_history(src_id, dst_id);

CREATE TABLE IF NOT EXISTS routes(
  id          INTEGER PRIMARY KEY,
  uuid        TEXT UNIQUE NOT NULL,
  title       TEXT NOT NULL,
  problem     TEXT NOT NULL DEFAULT '',
  steps       TEXT NOT NULL DEFAULT '[]',   -- JSON array
  article_ids TEXT NOT NULL DEFAULT '[]',   -- JSON array, sorted
  rationale   TEXT NOT NULL DEFAULT '',
  model_label TEXT NOT NULL DEFAULT '',
  status      TEXT NOT NULL DEFAULT 'draft' CHECK(status IN ('draft','validated','rejected')),
  created_at  REAL NOT NULL
);

-- Subject rotation: when each article was last used as a subject.
CREATE TABLE IF NOT EXISTS subject_rotation(
  article_id  INTEGER PRIMARY KEY,
  last_seen   REAL NOT NULL
);

-- Links whose re-evaluation verdict was unreadable rest for a while.
CREATE TABLE IF NOT EXISTS reeval_rest(
  link_id     INTEGER PRIMARY KEY,
  until       REAL NOT NULL
);
"""

FTS_TRIGRAM = ("CREATE VIRTUAL TABLE IF NOT EXISTS articles_fts USING fts5("
               "title, tags, body, content='', tokenize='trigram')")
FTS_FALLBACK = ("CREATE VIRTUAL TABLE IF NOT EXISTS articles_fts USING fts5("
                "title, tags, body, content='')")


def norm(s: str) -> str:
    """Lower-case and strip accents; applied to the index and to queries."""
    nfd = unicodedata.normalize("NFD", (s or "").lower())
    return "".join(c for c in nfd if not unicodedata.combining(c))


def connect(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    try:
        conn.execute(FTS_TRIGRAM)       # substring matching, SQLite >= 3.34
    except sqlite3.OperationalError:
        conn.execute(FTS_FALLBACK)
    return conn


# ── corpus (the only writer of `articles`) ──────────────────────────────────

def load_corpus(conn, articles: list[dict]) -> int:
    """Replace the corpus. Each article: {id, title, tags, body, updated_at?}."""
    now = time.time()
    with conn:
        conn.execute("INSERT INTO articles_fts(articles_fts) VALUES('delete-all')")
        for a in articles:
            tags = list(a.get("tags") or [])
            conn.execute(
                "INSERT INTO articles(id, title, tags, body, updated_at) VALUES(?,?,?,?,?)"
                " ON CONFLICT(id) DO UPDATE SET title=excluded.title, tags=excluded.tags,"
                " body=excluded.body, updated_at=excluded.updated_at",
                (int(a["id"]), a["title"], json.dumps(tags), a.get("body") or "",
                 float(a.get("updated_at") or now)))
        for r in conn.execute("SELECT id, title, tags, body FROM articles"):
            conn.execute("INSERT INTO articles_fts(rowid, title, tags, body) VALUES(?,?,?,?)",
                         (r["id"], norm(r["title"]), norm(" ".join(json.loads(r["tags"]))),
                          norm(r["body"])))
    return len(articles)


def get_article(conn, article_id: int):
    r = conn.execute("SELECT * FROM articles WHERE id = ?", (article_id,)).fetchone()
    if r is None:
        return None
    d = dict(r)
    d["tags"] = json.loads(d["tags"])
    return d


def article_ids(conn) -> set[int]:
    return {r[0] for r in conn.execute("SELECT id FROM articles")}


# ── links (+ history, in the same transaction) ──────────────────────────────

def _history(conn, src, dst, kind, event, before=None, after=None, at=None):
    before, after = before or {}, after or {}
    conn.execute(
        "INSERT INTO links_history(src_id, dst_id, kind, event, old_strength, new_strength,"
        " old_model, new_model, old_rationale, new_rationale, at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        (src, dst, kind, event, before.get("strength"), after.get("strength"),
         before.get("model_label"), after.get("model_label"),
         before.get("rationale"), after.get("rationale"), at or time.time()))


def upsert_links(conn, links: list[dict], now: float | None = None) -> dict:
    """Insert or update links keyed on (src, dst, kind); history is written for
    every creation and every effective change. Links are expected to come out of
    :mod:`kbgraph.validate`; the store re-checks the invariants it can enforce
    cheaply (closed kind set, no self-link) as a second line of defence."""
    now = now or time.time()
    created = modified = unchanged = refused = 0
    with conn:
        for l in links:
            src, dst, kind = int(l["src_id"]), int(l["dst_id"]), l["kind"]
            if kind not in LINK_KINDS or src == dst:
                refused += 1
                continue
            after = {"strength": float(l["strength"]), "rationale": l.get("rationale") or "",
                     "model_label": l.get("model_label") or ""}
            row = conn.execute(
                "SELECT strength, rationale, model_label FROM links"
                " WHERE src_id=? AND dst_id=? AND kind=?", (src, dst, kind)).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO links(src_id, dst_id, kind, strength, rationale, model_label,"
                    " created_at) VALUES(?,?,?,?,?,?,?)",
                    (src, dst, kind, after["strength"], after["rationale"],
                     after["model_label"], now))
                _history(conn, src, dst, kind, "created", None, after, now)
                created += 1
                continue
            before = dict(row)
            if (abs(before["strength"] - after["strength"]) < 1e-9
                    and before["rationale"] == after["rationale"]
                    and before["model_label"] == after["model_label"]):
                unchanged += 1
                continue
            conn.execute(
                "UPDATE links SET strength=?, rationale=?, model_label=?"
                " WHERE src_id=? AND dst_id=? AND kind=?",
                (after["strength"], after["rationale"], after["model_label"], src, dst, kind))
            _history(conn, src, dst, kind, "modified", before, after, now)
            modified += 1
    return {"created": created, "modified": modified, "unchanged": unchanged,
            "refused": refused}


def purge_links(conn, days: float = 30, min_strength: float = 0.55,
                now: float | None = None) -> int:
    """Delete weak automatic links older than `days`; each deletion is historised."""
    now = now or time.time()
    cutoff = now - days * 86400
    with conn:
        rows = conn.execute(
            "SELECT * FROM links WHERE status='auto' AND strength < ? AND created_at < ?",
            (min_strength, cutoff)).fetchall()
        for r in rows:
            _history(conn, r["src_id"], r["dst_id"], r["kind"], "purged", dict(r), None, now)
            conn.execute("DELETE FROM links WHERE id = ?", (r["id"],))
    return len(rows)


def all_links(conn) -> list[dict]:
    return [dict(r) for r in conn.execute("SELECT * FROM links ORDER BY id")]


def linked_ids(conn, article_id: int) -> set[int]:
    """Articles already linked to `article_id`, in either direction, any kind."""
    return {r[0] for r in conn.execute(
        "SELECT dst_id FROM links WHERE src_id = ? UNION SELECT src_id FROM links WHERE dst_id = ?",
        (article_id, article_id))}


def history(conn, article_id: int | None = None, event: str | None = None) -> list[dict]:
    sql, where, params = "SELECT * FROM links_history", [], []
    if article_id is not None:
        where.append("(src_id = ? OR dst_id = ?)")
        params += [article_id, article_id]
    if event:
        where.append("event = ?")
        params.append(event)
    if where:
        sql += " WHERE " + " AND ".join(where)
    return [dict(r) for r in conn.execute(sql + " ORDER BY id", params)]


# ── routes ──────────────────────────────────────────────────────────────────

def insert_route(conn, route: dict, now: float | None = None) -> int:
    with conn:
        cur = conn.execute(
            "INSERT INTO routes(uuid, title, problem, steps, article_ids, rationale, model_label,"
            " created_at) VALUES(?,?,?,?,?,?,?,?)",
            (str(uuidlib.uuid4()), route["title"], route.get("problem") or "",
             json.dumps(route.get("steps") or []), json.dumps(sorted(route["article_ids"])),
             route.get("rationale") or "", route.get("model_label") or "", now or time.time()))
    return cur.lastrowid


def set_route_status(conn, route_id: int, status: str) -> bool:
    if status not in ROUTE_STATUSES:
        raise ValueError(f"status must be one of {sorted(ROUTE_STATUSES)}")
    with conn:
        cur = conn.execute("UPDATE routes SET status = ? WHERE id = ?", (status, route_id))
    return cur.rowcount == 1


def list_routes(conn, status: str | None = None) -> list[dict]:
    sql, params = "SELECT * FROM routes", []
    if status:
        sql += " WHERE status = ?"
        params.append(status)
    out = []
    for r in conn.execute(sql + " ORDER BY id", params):
        d = dict(r)
        d["steps"] = json.loads(d["steps"])
        d["article_ids"] = json.loads(d["article_ids"])
        out.append(d)
    return out


# ── rotation state ──────────────────────────────────────────────────────────

def mark_subject(conn, article_id: int, now: float | None = None):
    with conn:
        conn.execute("INSERT INTO subject_rotation(article_id, last_seen) VALUES(?,?)"
                     " ON CONFLICT(article_id) DO UPDATE SET last_seen=excluded.last_seen",
                     (article_id, now or time.time()))


def resting_subjects(conn, since: float) -> set[int]:
    return {r[0] for r in conn.execute(
        "SELECT article_id FROM subject_rotation WHERE last_seen >= ?", (since,))}


def rest_link(conn, link_id: int, until: float):
    with conn:
        conn.execute("INSERT INTO reeval_rest(link_id, until) VALUES(?,?)"
                     " ON CONFLICT(link_id) DO UPDATE SET until=excluded.until", (link_id, until))


def resting_links(conn, now: float) -> set[int]:
    return {r[0] for r in conn.execute("SELECT link_id FROM reeval_rest WHERE until > ?", (now,))}
