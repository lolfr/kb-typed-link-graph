"""Command-line entry point: ``python -m kbgraph <command>``.

The database path comes from ``--db`` or ``KBGRAPH_DB`` (default ``kbgraph.sqlite``).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

from . import graph, pipeline, store
from .llm import OpenAICompatibleClient, load_script


def parse_article(path: str) -> dict:
    """Markdown with a minimal front matter block (no YAML dependency)::

        ---
        id: 3
        title: Something broke
        tags: docker, logs
        updated: 2026-01-10T08:00:00Z
        ---
        body...
    """
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if not text.startswith("---\n"):
        raise ValueError(f"{path}: missing front matter")
    head, body = text[4:].split("\n---\n", 1)
    meta = {}
    for line in head.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    art = {"id": int(meta["id"]), "title": meta["title"],
           "tags": [t.strip() for t in meta.get("tags", "").split(",") if t.strip()],
           "body": body.strip()}
    if meta.get("updated"):
        art["updated_at"] = _ts(meta["updated"])
    return art


def _ts(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc).timestamp()


def _client(args):
    if args.script:
        return load_script(args.script)
    return OpenAICompatibleClient()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="kbgraph", description=__doc__)
    ap.add_argument("--db", default=os.environ.get("KBGRAPH_DB", "kbgraph.sqlite"))
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("load", help="import a directory of markdown articles")
    p.add_argument("directory")

    p = sub.add_parser("run", help="one nightly pass (links, re-evaluation, routes, purge)")
    p.add_argument("--script", help="replay answers from a JSON script instead of calling a model")
    p.add_argument("--limit", type=int, default=pipeline.MAX_LINK_CALLS)
    p.add_argument("--subject", type=int)
    p.add_argument("--reeval-label", help="re-evaluate links written under this model label")
    p.add_argument("--reeval", type=int, default=0, help="how many links to re-evaluate")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--now", help="ISO timestamp to run 'as of' (reproducible examples)")

    p = sub.add_parser("routes", help="list routes")
    p.add_argument("--status", choices=["draft", "validated", "rejected"])

    p = sub.add_parser("route-status", help="human review: validate or reject a route")
    p.add_argument("route_id", type=int)
    p.add_argument("status", choices=["draft", "validated", "rejected"])

    p = sub.add_parser("see-also", help="neighbours + route for a list of search results")
    p.add_argument("ids", type=int, nargs="+")

    p = sub.add_parser("history", help="link history")
    p.add_argument("--article", type=int)
    p.add_argument("--event", choices=["created", "modified", "purged"])

    p = sub.add_parser("export", help="dump the graph")
    p.add_argument("--format", choices=["json", "mermaid", "dot"], default="json")
    p.add_argument("--min-strength", type=float, default=0.0)

    args = ap.parse_args(argv)
    conn = store.connect(args.db)

    if args.cmd == "load":
        arts = [parse_article(os.path.join(args.directory, n))
                for n in sorted(os.listdir(args.directory)) if n.endswith(".md")]
        print(f"loaded {store.load_corpus(conn, arts)} articles into {args.db}")
    elif args.cmd == "run":
        now = _ts(args.now) if args.now else None
        rep = pipeline.run(conn, _client(args), limit=args.limit, subject=args.subject,
                           reeval_label=args.reeval_label, reeval_n=args.reeval,
                           dry_run=args.dry_run, now=now)
        print(f"subjects: {rep.subjects}")
        print("\n".join(rep.log))
        print(f"summary: proposed {rep.proposed}, kept {rep.kept}, "
              f"rejected {sum(rep.rejections.values())} {dict(sorted(rep.rejections.items()))}, "
              f"routes {len(rep.routes_written)} (rejected {rep.routes_rejected or 0})"
              + (f", re-evaluation {rep.reeval}" if rep.reeval else ""))
    elif args.cmd == "routes":
        for r in store.list_routes(conn, args.status):
            print(f"R{r['id']} [{r['status']}] {r['title']}  articles={r['article_ids']}")
            for i, s in enumerate(r["steps"], 1):
                print(f"   {i}. {s}")
    elif args.cmd == "route-status":
        ok = store.set_route_status(conn, args.route_id, args.status)
        print("ok" if ok else "unknown route")
        return 0 if ok else 1
    elif args.cmd == "see-also":
        print(json.dumps(graph.see_also(conn, args.ids), indent=2))
    elif args.cmd == "history":
        for h in store.history(conn, args.article, args.event):
            print(f"{h['event']:8} #{h['src_id']}->#{h['dst_id']} {h['kind']:15} "
                  f"{h['old_strength']} ({h['old_model']}) -> {h['new_strength']} ({h['new_model']})")
    elif args.cmd == "export":
        data = graph.export(conn)
        if args.format == "json":
            print(json.dumps(data, indent=2))
        elif args.format == "mermaid":
            sys.stdout.write(graph.to_mermaid(data, args.min_strength))
        else:
            sys.stdout.write(graph.to_dot(data, args.min_strength))
    return 0


if __name__ == "__main__":
    sys.exit(main())
