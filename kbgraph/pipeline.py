"""The nightly batch: propose links, re-evaluate old ones, synthesise routes, purge.

One run (the original ran from cron at night, on a shared local GPU):

1. pick subjects: articles updated in the last 26 h first, then the least
   linked articles that are not resting (a subject rests SUBJECT_COOLDOWN_DAYS
   after being processed — without rotation the same poorly-linked articles
   came back every night and burnt the budget);
2. for each subject, preselect candidates by FTS, excluding articles already
   linked to it; ask the model for typed links; validate; write;
3. optionally re-evaluate links written by an older model label;
4. find strong ego-neighbourhoods not yet covered by a route and ask for a
   route synthesis on each (capped per night); validate; write as `draft`;
5. purge weak automatic links older than 30 days (history keeps them).

Budget per night: MAX_LINK_CALLS + MAX_ROUTE_CALLS (+ re-evaluations).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from . import store
from .prompts import (LINKS_SCHEMA, REEVAL_SCHEMA, ROUTE_SCHEMA, link_prompt,
                      reeval_prompt, route_prompt)
from .search import candidates_for
from .validate import validate_links, validate_reeval, validate_route

MAX_LINK_CALLS = 12
MAX_ROUTE_CALLS = 3
CANDIDATES_PER_SUBJECT = 5
RECENT_HOURS = 26
SUBJECT_COOLDOWN_DAYS = 21
ROUTE_MIN_STRENGTH = 0.85   # edges strong enough to form a route neighbourhood
ROUTE_MAX_JACCARD = 0.5     # above this, a neighbourhood counts as already covered
ROUTE_MIN_SIZE, ROUTE_MAX_SIZE = 3, 6
REEVAL_REST_DAYS = 14
PURGE_DAYS, PURGE_MIN_STRENGTH = 30, 0.55


@dataclass
class RunReport:
    subjects: list = field(default_factory=list)
    proposed: int = 0
    kept: int = 0
    rejections: dict = field(default_factory=dict)     # reason -> count
    reeval: dict = field(default_factory=dict)
    routes_written: list = field(default_factory=list)
    routes_rejected: dict = field(default_factory=dict)
    purged: int = 0
    log: list = field(default_factory=list)

    def note(self, msg):
        self.log.append(msg)

    def count(self, bucket: dict, reason: str):
        bucket[reason] = bucket.get(reason, 0) + 1


def pick_subjects(conn, limit, now, forced=None):
    if forced is not None:
        return [forced]
    recent = [r[0] for r in conn.execute(
        "SELECT id FROM articles WHERE updated_at >= ? ORDER BY updated_at DESC LIMIT 8",
        (now - RECENT_HOURS * 3600,))]
    resting = store.resting_subjects(conn, now - SUBJECT_COOLDOWN_DAYS * 86400)
    least_linked = [r[0] for r in conn.execute(
        "SELECT a.id, COUNT(l.id) AS n FROM articles a"
        " LEFT JOIN links l ON l.src_id = a.id OR l.dst_id = a.id"
        " GROUP BY a.id ORDER BY n ASC, a.id ASC")]
    fill = [i for i in least_linked if i not in recent and i not in resting]
    return (recent + fill)[:limit]


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0


def ego_clusters(links, centers, min_strength=ROUTE_MIN_STRENGTH,
                 min_size=ROUTE_MIN_SIZE, max_size=ROUTE_MAX_SIZE):
    """For each centre: itself plus its strongest neighbours (edges >= min_strength),
    truncated to max_size. Connected components were the original approach; they
    stopped working once the graph percolated into one giant component, hence
    ego-neighbourhoods."""
    nbrs: dict[int, dict[int, float]] = {}
    for l in links:
        s = float(l["strength"])
        if s < min_strength:
            continue
        for a, b in ((l["src_id"], l["dst_id"]), (l["dst_id"], l["src_id"])):
            cur = nbrs.setdefault(a, {})
            cur[b] = max(cur.get(b, 0.0), s)
    out = []
    for c in centers:
        best = sorted((nbrs.get(c) or {}).items(), key=lambda kv: (-kv[1], kv[0]))[:max_size - 1]
        cluster = sorted({c} | {n for n, _ in best})
        if len(cluster) >= min_size:
            out.append(cluster)
    return out


def run(conn, client, *, limit=MAX_LINK_CALLS, subject=None, reeval_label=None,
        reeval_n=0, dry_run=False, now=None) -> RunReport:
    now = now or time.time()
    rep = RunReport()
    known = store.article_ids(conn)

    # 1-2. links ────────────────────────────────────────────────────────────
    rep.subjects = pick_subjects(conn, min(limit, MAX_LINK_CALLS), now, subject)
    touched: list[int] = []
    for sid in rep.subjects:
        subj = store.get_article(conn, sid)
        if subj is None:
            continue
        if not dry_run:
            store.mark_subject(conn, sid, now)
        already = store.linked_ids(conn, sid)
        cands = candidates_for(conn, subj, already, CANDIDATES_PER_SUBJECT)
        if not cands:
            rep.note(f"#{sid}: no new candidate ({len(already)} already linked), skipped")
            continue
        try:
            raw, label = client.complete_json(link_prompt(subj, cands), LINKS_SCHEMA, 700)
        except Exception as e:  # noqa: BLE001 — one failed call must not stop the night
            rep.note(f"#{sid}: model call failed ({e}), skipped")
            continue
        res = validate_links(raw, subject_id=sid, candidate_ids=[c["id"] for c in cands],
                             known_article_ids=known, already_linked=already,
                             model_label=label)
        n_prop = len(raw.get("links") or []) if isinstance(raw, dict) and isinstance(
            raw.get("links"), list) else 0
        rep.proposed += n_prop
        rep.kept += len(res.kept)
        for reason, _ in res.rejected:
            rep.count(rep.rejections, reason)
        rep.note(f"#{sid} ({label}): {n_prop} proposed -> {len(res.kept)} kept"
                 + "".join(f"\n    rejected [{r}] {item!r:.100}" for r, item in res.rejected)
                 + "".join(f"\n    -> #{k['dst_id']} {k['kind']} {k['strength']}"
                           for k in res.kept))
        if res.kept and not dry_run:
            store.upsert_links(conn, res.kept, now)
        for k in res.kept:
            for i in (k["src_id"], k["dst_id"]):
                if i not in touched:
                    touched.append(i)

    # 3. re-evaluation of an older model's links ───────────────────────────
    if reeval_label and reeval_n > 0:
        rep.reeval = reevaluate(conn, client, reeval_label, reeval_n, dry_run, now, rep)

    # 4. routes ─────────────────────────────────────────────────────────────
    links = store.all_links(conn)
    degree: dict[int, int] = {}
    for l in links:
        if l["strength"] >= ROUTE_MIN_STRENGTH:
            for i in (l["src_id"], l["dst_id"]):
                degree[i] = degree.get(i, 0) + 1
    centers = touched + [i for i, _ in sorted(degree.items(), key=lambda kv: (-kv[1], kv[0]))
                         if i not in touched]
    taken = [r["article_ids"] for r in store.list_routes(conn)]
    calls = 0
    for cluster in ego_clusters(links, centers):
        if calls >= MAX_ROUTE_CALLS:
            break
        if any(jaccard(cluster, t) >= ROUTE_MAX_JACCARD for t in taken):
            continue
        taken.append(cluster)
        arts = [store.get_article(conn, i) for i in cluster]
        inner = [l for l in links if l["src_id"] in cluster and l["dst_id"] in cluster]
        try:
            raw, label = client.complete_json(route_prompt(arts, inner), ROUTE_SCHEMA, 900)
        except Exception as e:  # noqa: BLE001
            rep.note(f"route {cluster}: model call failed ({e}), skipped")
            continue
        calls += 1
        res = validate_route(raw, cluster=cluster, model_label=label)
        if not res.kept:
            reason = res.rejected[0][0]
            rep.count(rep.routes_rejected, reason)
            rep.note(f"route {cluster}: rejected [{reason}]")
            continue
        route = res.kept[0]
        if not dry_run:
            route["id"] = store.insert_route(conn, route, now)
        rep.routes_written.append(route)
        rep.note(f"route ({label}) on {cluster}: \"{route['title']}\", "
                 f"{len(route['steps'])} steps, status draft")

    # 5. purge ──────────────────────────────────────────────────────────────
    if not dry_run:
        rep.purged = store.purge_links(conn, PURGE_DAYS, PURGE_MIN_STRENGTH, now)
        rep.note(f"purge: {rep.purged} link(s)")
    return rep


def reevaluate(conn, client, label, n, dry_run, now, rep):
    """Re-read up to `n` links still carrying model label `label`, strongest first."""
    resting = store.resting_links(conn, now)
    rows = [dict(r) for r in conn.execute(
        "SELECT * FROM links WHERE model_label = ? ORDER BY strength DESC, created_at ASC, id ASC",
        (label,)) if r["id"] not in resting][:n]
    tally = {"confirm": 0, "correct": 0, "delete": 0, "unreadable": 0}
    for l in rows:
        a, b = store.get_article(conn, l["src_id"]), store.get_article(conn, l["dst_id"])
        try:
            raw, new_label = client.complete_json(reeval_prompt(a, b, l), REEVAL_SCHEMA, 400)
        except Exception as e:  # noqa: BLE001
            rep.note(f"re-eval #{l['src_id']}->#{l['dst_id']}: call failed ({e}), stopping")
            break
        res = validate_reeval(raw, link=l, model_label=new_label)
        if not res.kept:
            tally["unreadable"] += 1
            if not dry_run:
                store.rest_link(conn, l["id"], now + REEVAL_REST_DAYS * 86400)
            rep.note(f"re-eval #{l['src_id']}->#{l['dst_id']}: unreadable "
                     f"[{res.rejected[0][0]}], resting {REEVAL_REST_DAYS} d")
            continue
        verdict = raw["verdict"]
        if verdict != "delete" and res.kept[0]["strength"] == 0.0:
            verdict = "delete"          # confirmed but below threshold counts as delete
        if verdict == "correct" and res.kept[0]["kind"] == l["kind"] and abs(
                res.kept[0]["strength"] - l["strength"]) < 0.1:
            verdict = "confirm"
        tally[verdict] += 1
        rep.note(f"re-eval #{l['src_id']}->#{l['dst_id']} {l['kind']} {l['strength']}: "
                 f"{verdict} -> {res.kept[0]['kind']} {res.kept[0]['strength']}")
        if not dry_run:
            store.upsert_links(conn, res.kept, now)
    return tally
