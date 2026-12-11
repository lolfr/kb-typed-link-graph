"""Candidate preselection by full-text search.

The model never sees the whole corpus: for each subject, a cheap FTS5 query
(title + tags of the subject, OR-combined, bm25 weighted title x3 / tags x2 /
body x1) preselects a handful of candidates. The model may only link to those,
which is what makes its answer checkable.
"""
from __future__ import annotations

import json

from .store import norm

FTS_POOL = 25


def _terms(text: str) -> list[str]:
    # trigram FTS needs >= 3 characters per term; quotes are stripped to keep
    # the MATCH expression well-formed whatever the title contains.
    return [t for t in (w.replace('"', "") for w in norm(text).split()) if len(t) >= 3]


def search_ids(conn, query: str, limit: int = FTS_POOL) -> list[int]:
    terms = _terms(query)
    if not terms:
        return []
    match = " OR ".join(f'"{t}"' for t in dict.fromkeys(terms))
    return [r[0] for r in conn.execute(
        "SELECT rowid FROM articles_fts WHERE articles_fts MATCH ?"
        " ORDER BY bm25(articles_fts, 3.0, 2.0, 1.0) LIMIT ?", (match, limit))]


def candidates_for(conn, subject: dict, exclude: set[int], n: int = 5) -> list[dict]:
    """Up to `n` candidate articles for `subject`, excluding the subject itself
    and everything in `exclude` (typically: articles already linked to it)."""
    query = subject["title"] + " " + " ".join(subject["tags"])
    out = []
    for aid in search_ids(conn, query):
        if aid == subject["id"] or aid in exclude:
            continue
        r = conn.execute("SELECT id, title, tags, body FROM articles WHERE id = ?",
                         (aid,)).fetchone()
        if r is None:
            continue
        out.append({"id": r["id"], "title": r["title"], "tags": json.loads(r["tags"]),
                    "body": r["body"]})
        if len(out) >= n:
            break
    return out
