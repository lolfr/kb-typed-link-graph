import math

import pytest

from kbgraph.validate import (LINK_KINDS, MAX_LINKS_PER_SUBJECT, validate_links,
                              validate_reeval, validate_route)

KNOWN = set(range(1, 20))
CANDS = [2, 3, 4, 5, 6]


def link(dst=2, kind="same_pattern", strength=0.8, rationale="A concrete reason."):
    return {"dst_id": dst, "kind": kind, "strength": strength, "rationale": rationale}


_UNSET = object()


def run(*items, already=(), cands=CANDS, raw=_UNSET):
    payload = {"links": list(items)} if raw is _UNSET else raw
    return validate_links(payload, subject_id=1, candidate_ids=cands, known_article_ids=KNOWN,
                          already_linked=already, model_label="m")


def reasons(res):
    return [r for r, _ in res.rejected]


def test_valid_link_is_kept_and_normalised():
    res = run(link(rationale="  spaced   out \n text  ", strength=0.833))
    assert reasons(res) == []
    assert res.kept == [{"src_id": 1, "dst_id": 2, "kind": "same_pattern", "strength": 0.83,
                         "rationale": "spaced out text", "model_label": "m"}]


@pytest.mark.parametrize("raw", [None, [], "links", {"links": None}, {"links": {}}, {"edges": []}])
def test_bad_shape(raw):
    assert reasons(run(raw=raw)) == ["bad_shape"]
    assert run(raw=raw).kept == []


def test_empty_answer_is_fine():
    res = run(raw={"links": []})
    assert res.kept == [] and res.rejected == []


def test_non_dict_item():
    assert reasons(run("not a link", 7)) == ["bad_item", "bad_item"]


@pytest.mark.parametrize("dst", ["2", "#2", 2.5, True, None, [2]])
def test_dst_must_be_strict_int(dst):
    assert reasons(run(link(dst=dst))) == ["dst_not_int"]


def test_integral_float_dst_is_accepted():
    assert run(link(dst=2.0)).kept[0]["dst_id"] == 2


def test_self_link_rejected():
    assert reasons(run(link(dst=1), cands=[1, 2])) == ["self_link"]


def test_unknown_article_rejected_even_if_listed_as_candidate():
    assert reasons(run(link(dst=99), cands=[99])) == ["unknown_article"]


def test_existing_article_outside_candidates_rejected():
    assert reasons(run(link(dst=9))) == ["not_a_candidate"]


def test_already_linked_pair_rejected():
    assert reasons(run(link(dst=2), already={2})) == ["already_linked"]


@pytest.mark.parametrize("kind", ["related", "SAME_PATTERN", "", None, 3])
def test_kind_must_be_in_closed_set(kind):
    assert reasons(run(link(kind=kind))) == ["unknown_kind"]


@pytest.mark.parametrize("kind", LINK_KINDS)
def test_every_closed_kind_accepted(kind):
    assert run(link(kind=kind)).kept[0]["kind"] == kind


@pytest.mark.parametrize("s", [1.7, 85, -0.1, math.nan, math.inf, "0.9", None, True])
def test_strength_out_of_scale_rejected_not_clamped(s):
    assert reasons(run(link(strength=s))) == ["bad_strength"]


def test_strength_below_threshold():
    assert reasons(run(link(strength=0.49))) == ["too_weak"]
    assert run(link(strength=0.5)).kept


@pytest.mark.parametrize("r", ["", "   ", None, 42])
def test_rationale_required(r):
    assert reasons(run(link(rationale=r))) == ["no_rationale"]


def test_rationale_truncated():
    assert len(run(link(rationale="x" * 1000)).kept[0]["rationale"]) == 300


def test_duplicate_in_answer_keeps_strongest():
    res = run(link(dst=2, strength=0.6), link(dst=2, strength=0.9))
    assert [k["strength"] for k in res.kept] == [0.9]
    assert reasons(res) == ["duplicate_in_answer"]
    assert res.rejected[0][1]["strength"] == 0.6


def test_same_pair_different_kinds_are_distinct():
    res = run(link(dst=2, kind="chain"), link(dst=2, kind="same_pattern"))
    assert len(res.kept) == 2


def test_over_limit_keeps_strongest():
    items = [link(dst=d, strength=0.5 + d / 100) for d in CANDS]
    res = run(*items)
    assert len(res.kept) == MAX_LINKS_PER_SUBJECT
    assert reasons(res) == ["over_limit"]
    assert res.rejected[0][1]["dst_id"] == 2      # the weakest one


# ── routes ──────────────────────────────────────────────────────────────────

def route(**over):
    r = {"title": "T", "problem": "P", "rationale": "R",
         "steps": ["do #1", "then #2", "check #3"]}
    r.update(over)
    return r


def rv(raw, cluster=(1, 2, 3)):
    return validate_route(raw, cluster=list(cluster), model_label="m")


def test_valid_route():
    res = rv(route())
    assert res.rejected == []
    assert res.kept[0]["article_ids"] == [1, 2, 3]


@pytest.mark.parametrize("over,reason", [
    ({"title": ""}, "no_title"),
    ({"problem": None}, "no_problem"),
    ({"steps": "one, two"}, "bad_steps"),
    ({"steps": ["#1", ""]}, "bad_steps"),
    ({"steps": ["#1 only"]}, "step_count"),
    ({"steps": ["#1"] * 7}, "step_count"),
    ({"steps": ["see #1", "see #9"]}, "cites_outside_cluster"),
    ({"rationale": "because of #42", "steps": ["#1", "#2"]}, "cites_outside_cluster"),
    ({"steps": ["restart it", "check it"]}, "no_citation"),
])
def test_route_rejections(over, reason):
    res = rv(route(**over))
    assert res.kept == [] and [r for r, _ in res.rejected] == [reason]


def test_route_bad_shape():
    assert [r for r, _ in rv(["x"]).rejected] == ["bad_shape"]


# ── re-evaluation ───────────────────────────────────────────────────────────

OLD = {"src_id": 1, "dst_id": 2, "kind": "chain", "strength": 0.9}


def re(raw):
    return validate_reeval(raw, link=OLD, model_label="new")


def test_reeval_confirm_rewrites_with_new_label():
    res = re({"verdict": "confirm", "kind": "chain", "strength": 0.8, "rationale": "ok"})
    assert res.kept == [{"src_id": 1, "dst_id": 2, "kind": "chain", "strength": 0.8,
                         "rationale": "ok", "model_label": "new"}]


def test_reeval_kind_change_zeroes_old_row():
    res = re({"verdict": "correct", "kind": "same_root_cause", "strength": 0.9, "rationale": "x"})
    assert [(k["kind"], k["strength"]) for k in res.kept] == [("same_root_cause", 0.9), ("chain", 0.0)]


@pytest.mark.parametrize("raw", [
    {"verdict": "delete", "kind": "chain", "strength": 0.9, "rationale": "decorative"},
    {"verdict": "confirm", "kind": "chain", "strength": 0.2, "rationale": "weak"},
])
def test_reeval_delete_or_weak_zeroes_existing_row(raw):
    res = re(raw)
    assert [(k["kind"], k["strength"]) for k in res.kept] == [("chain", 0.0)]


@pytest.mark.parametrize("raw,reason", [
    ({"verdict": "maybe", "kind": "chain", "strength": 0.5}, "unknown_verdict"),
    ({"verdict": "confirm", "kind": "related", "strength": 0.5}, "unknown_kind"),
    ({"verdict": "confirm", "kind": "chain", "strength": 2}, "bad_strength"),
    ("confirm", "bad_shape"),
])
def test_reeval_unreadable_writes_nothing(raw, reason):
    res = re(raw)
    assert res.kept == [] and res.rejected[0][0] == reason
