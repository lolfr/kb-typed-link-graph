"""Read side: what a search result shows next to itself, and graph exports.

`see_also` mirrors the read endpoint of the original service: given the ids a
full-text search returned, add their strong neighbours (strength >= 0.85, or
contradictions from 0.6 — a contradiction is worth showing earlier), never an
article already in the results, and the best matching route that has not been
rejected (validated routes first).
"""
from __future__ import annotations

from . import store

NEIGHBOUR_MIN = 0.85
CONTRADICTS_MIN = 0.6


def see_also(conn, ids: list[int], per_result: int = 2) -> dict:
    ids = list(dict.fromkeys(ids))[:20]
    if not ids:
        return {"neighbours": {}, "route": None}
    marks = ",".join("?" * len(ids))
    rows = conn.execute(
        f"SELECT src_id, dst_id, kind, strength FROM links"
        f" WHERE (src_id IN ({marks}) OR dst_id IN ({marks}))"
        f"   AND (strength >= ? OR (kind = 'contradicts' AND strength >= ?))"
        f" ORDER BY (kind = 'contradicts') DESC, strength DESC",
        (*ids, *ids, NEIGHBOUR_MIN, CONTRADICTS_MIN)).fetchall()
    seen, out = set(ids), {}
    for l in rows:
        for hit, other in ((l["src_id"], l["dst_id"]), (l["dst_id"], l["src_id"])):
            if hit in ids and other not in seen and len(out.get(hit, [])) < per_result:
                seen.add(other)
                art = store.get_article(conn, other)
                out.setdefault(hit, []).append({"id": other, "title": art["title"] if art else "?",
                                                "kind": l["kind"], "strength": l["strength"]})
    best, route = None, None
    for r in store.list_routes(conn):
        if r["status"] == "rejected":
            continue
        cover = len(set(ids) & set(r["article_ids"]))
        if cover >= 2 or ids[0] in r["article_ids"]:
            key = (r["status"] != "validated", -cover, r["id"])
            if best is None or key < best:
                best, route = key, {k: r[k] for k in ("id", "title", "status", "article_ids")}
    return {"neighbours": out, "route": route}


def export(conn) -> dict:
    arts = [store.get_article(conn, i) for i in sorted(store.article_ids(conn))]
    return {
        "articles": [{"id": a["id"], "title": a["title"], "tags": a["tags"]} for a in arts],
        "links": [{k: l[k] for k in ("src_id", "dst_id", "kind", "strength", "rationale",
                                     "model_label")} for l in store.all_links(conn)],
        "routes": [{k: r[k] for k in ("id", "title", "problem", "steps", "article_ids",
                                      "status", "model_label")} for r in store.list_routes(conn)],
    }


_EDGE = {"same_root_cause": "-->", "same_pattern": "-.->", "contradicts": "x--x",
         "generalizes": "==>", "chain": "-->"}


def to_mermaid(data: dict, min_strength: float = 0.0) -> str:
    lines = ["graph LR"]
    for a in data["articles"]:
        title = a["title"].replace('"', "'")
        lines.append(f'  A{a["id"]}["({a["id"]}) {title}"]')
    for l in data["links"]:
        if l["strength"] < min_strength:
            continue
        arrow = _EDGE.get(l["kind"], "-->")
        lines.append(f'  A{l["src_id"]} {arrow}|{l["kind"]} {l["strength"]:.2f}| A{l["dst_id"]}')
    return "\n".join(lines) + "\n"


def to_dot(data: dict, min_strength: float = 0.0) -> str:
    style = {"contradicts": "color=red, dir=both", "generalizes": "style=bold",
             "same_pattern": "style=dashed"}
    lines = ["digraph kb {", "  rankdir=LR; node [shape=box, fontsize=10];"]
    for a in data["articles"]:
        title = a["title"].replace("\\", "").replace('"', "'")
        lines.append(f'  a{a["id"]} [label="#{a["id"]} {title}"];')
    for l in data["links"]:
        if l["strength"] < min_strength:
            continue
        extra = style.get(l["kind"], "")
        lines.append(f'  a{l["src_id"]} -> a{l["dst_id"]} '
                     f'[label="{l["kind"]} {l["strength"]:.2f}"{", " + extra if extra else ""}];')
    lines.append("}")
    return "\n".join(lines) + "\n"
