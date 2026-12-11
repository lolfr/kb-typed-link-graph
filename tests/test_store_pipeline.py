import hashlib
import json
import os
import subprocess
import sys

import pytest

from kbgraph import graph, pipeline, store
from kbgraph.cli import parse_article
from kbgraph.llm import ScriptedClient, load_script, prompt_key

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(ROOT, "examples", "corpus")
SCRIPTS = os.path.join(ROOT, "examples", "scripts")
DAY = 86400
T0 = 1_771_644_600.0          # 2026-02-21T03:30:00Z


@pytest.fixture
def conn(tmp_path):
    c = store.connect(str(tmp_path / "t.sqlite"))
    arts = [parse_article(os.path.join(CORPUS, n)) for n in sorted(os.listdir(CORPUS))]
    store.load_corpus(c, arts)
    return c


def articles_digest(c):
    rows = c.execute("SELECT id, title, tags, body, updated_at FROM articles ORDER BY id").fetchall()
    return hashlib.sha256(json.dumps([tuple(r) for r in rows]).encode()).hexdigest()


# ── store ───────────────────────────────────────────────────────────────────

def test_upsert_writes_history_for_create_and_change_only(conn):
    l = {"src_id": 1, "dst_id": 2, "kind": "chain", "strength": 0.9, "rationale": "r",
         "model_label": "a"}
    assert store.upsert_links(conn, [l], T0)["created"] == 1
    assert store.upsert_links(conn, [l], T0)["unchanged"] == 1
    assert store.upsert_links(conn, [dict(l, strength=0.7, model_label="b")], T0)["modified"] == 1
    h = store.history(conn)
    assert [e["event"] for e in h] == ["created", "modified"]
    assert (h[1]["old_strength"], h[1]["new_strength"], h[1]["old_model"], h[1]["new_model"]) \
        == (0.9, 0.7, "a", "b")


def test_store_refuses_closed_set_violations_as_second_line(conn):
    bad = [{"src_id": 1, "dst_id": 1, "kind": "chain", "strength": 1},
           {"src_id": 1, "dst_id": 2, "kind": "related", "strength": 1}]
    assert store.upsert_links(conn, bad, T0)["refused"] == 2
    assert store.all_links(conn) == []


def test_purge_only_old_weak_auto_links_and_historises(conn):
    mk = lambda d, s: {"src_id": 1, "dst_id": d, "kind": "chain", "strength": s, "rationale": "r"}
    store.upsert_links(conn, [mk(2, 0.2), mk(3, 0.9)], T0 - 40 * DAY)   # old
    store.upsert_links(conn, [mk(4, 0.2)], T0 - 5 * DAY)                 # recent
    assert store.purge_links(conn, 30, 0.55, T0) == 1
    assert {l["dst_id"] for l in store.all_links(conn)} == {3, 4}
    assert store.history(conn, event="purged")[0]["dst_id"] == 2


def test_route_status_closed_set(conn):
    rid = store.insert_route(conn, {"title": "t", "article_ids": [3, 1, 2], "steps": ["#1"]})
    assert store.list_routes(conn)[0]["article_ids"] == [1, 2, 3]
    assert store.set_route_status(conn, rid, "validated")
    assert not store.set_route_status(conn, 999, "validated")
    with pytest.raises(ValueError):
        store.set_route_status(conn, rid, "approved")


# ── pipeline ────────────────────────────────────────────────────────────────

def test_ego_clusters_and_jaccard():
    links = [{"src_id": 1, "dst_id": 2, "strength": 0.9}, {"src_id": 1, "dst_id": 3, "strength": 0.86},
             {"src_id": 1, "dst_id": 4, "strength": 0.5}, {"src_id": 5, "dst_id": 6, "strength": 0.99}]
    assert pipeline.ego_clusters(links, [1, 5, 2]) == [[1, 2, 3]]
    assert pipeline.jaccard([1, 2, 3], [1, 2, 10]) == 0.5


def test_subject_rotation(conn):
    first = pipeline.pick_subjects(conn, 12, T0)
    for s in first:
        store.mark_subject(conn, s, T0)
    nxt = pipeline.pick_subjects(conn, 12, T0 + DAY)
    assert not set(nxt) & (set(first) - {14})      # 14 is "recent" and always comes back
    assert set(pipeline.pick_subjects(conn, 14, T0 + 22 * DAY)) == set(range(1, 15))


def test_night_one_matches_example_and_never_touches_articles(conn):
    before = articles_digest(conn)
    rep = pipeline.run(conn, load_script(os.path.join(SCRIPTS, "night1.json")), now=T0)
    assert articles_digest(conn) == before
    assert rep.kept == 10 and rep.proposed == 17
    assert rep.rejections == {"bad_strength": 1, "dst_not_int": 1, "duplicate_in_answer": 1,
                              "not_a_candidate": 1, "self_link": 1, "too_weak": 1,
                              "unknown_kind": 1}
    assert [r["article_ids"] for r in store.list_routes(conn)] == [[1, 2, 10], [6, 8, 9]]
    assert all(r["status"] == "draft" for r in store.list_routes(conn))
    # every stored link satisfies the invariants
    for l in store.all_links(conn):
        assert l["src_id"] != l["dst_id"] and 0.5 <= l["strength"] <= 1


def test_night_two_reevaluation_and_purge(conn):
    pipeline.run(conn, load_script(os.path.join(SCRIPTS, "night1.json")), now=T0)
    rep = pipeline.run(conn, load_script(os.path.join(SCRIPTS, "night2.json")), limit=3,
                       reeval_label="model-a", reeval_n=6, now=T0 + 32 * DAY)
    assert rep.reeval == {"confirm": 3, "correct": 1, "delete": 1, "unreadable": 1}
    assert rep.purged == 2
    kinds = {(l["src_id"], l["dst_id"]): l["kind"] for l in store.all_links(conn)}
    assert kinds[(1, 2)] == "same_root_cause" and (6, 9) not in kinds
    assert store.resting_links(conn, T0 + 33 * DAY)          # the unreadable verdict rests
    assert len(store.history(conn, event="purged")) == 2


def test_dry_run_writes_nothing(conn):
    rep = pipeline.run(conn, load_script(os.path.join(SCRIPTS, "night1.json")), now=T0,
                       dry_run=True)
    assert rep.kept == 10
    assert store.all_links(conn) == [] and store.list_routes(conn) == []
    assert store.history(conn) == []


def test_failed_model_call_skips_subject_only(conn):
    script = {"links:1": RuntimeError("timeout"),
              "links:3": {"links": [{"dst_id": 4, "kind": "same_root_cause", "strength": 0.9,
                                     "rationale": "same client id"}]}}
    client = ScriptedClient(script, prompt_key, label="x", default={"links": []})
    rep = pipeline.run(conn, client, now=T0)
    assert any("#1: model call failed" in m for m in rep.log)
    assert [(l["src_id"], l["dst_id"]) for l in store.all_links(conn)] == [(3, 4)]


def test_invalid_route_is_not_written(conn):
    links = [{"src_id": 1, "dst_id": d, "kind": "chain", "strength": 0.9, "rationale": "r",
              "model_label": "x"} for d in (2, 3)]
    store.upsert_links(conn, links, T0)
    bad = {"title": "t", "problem": "p", "rationale": "", "steps": ["see #1", "see #7"]}
    client = ScriptedClient({"route:1,2,3": bad}, prompt_key, default={"links": []})
    rep = pipeline.run(conn, client, now=T0)
    assert rep.routes_rejected == {"cites_outside_cluster": 1}
    assert store.list_routes(conn) == []


def test_see_also_prefers_validated_route_and_skips_rejected(conn):
    pipeline.run(conn, load_script(os.path.join(SCRIPTS, "night1.json")), now=T0)
    res = graph.see_also(conn, [8])
    assert res["neighbours"][8][0]["id"] == 9
    assert res["route"]["article_ids"] == [6, 8, 9]
    store.set_route_status(conn, res["route"]["id"], "rejected")
    assert graph.see_also(conn, [8])["route"] is None


def test_exports(conn):
    pipeline.run(conn, load_script(os.path.join(SCRIPTS, "night1.json")), now=T0)
    data = graph.export(conn)
    assert len(data["articles"]) == 14 and len(data["links"]) == 10
    assert graph.to_mermaid(data).startswith("graph LR")
    assert graph.to_dot(data, 0.9).count(" -> ") == 4      # 14-13, 1-2, 3-4, 8-9


def test_cli_example_script_runs(tmp_path):
    env = dict(os.environ, PYTHONPATH=ROOT)
    db = str(tmp_path / "cli.sqlite")
    for args in (["load", CORPUS],
                 ["run", "--script", os.path.join(SCRIPTS, "night1.json"),
                  "--now", "2026-02-21T03:30:00Z"],
                 ["export", "--format", "mermaid"]):
        r = subprocess.run([sys.executable, "-m", "kbgraph", "--db", db, *args],
                           capture_output=True, text=True, env=env, cwd=str(tmp_path))
        assert r.returncode == 0, r.stderr
    assert "contradicts" in r.stdout
