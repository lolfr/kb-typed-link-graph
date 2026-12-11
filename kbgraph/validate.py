"""Deterministic validation of everything the model proposes.

The model proposes, the code decides. Nothing a model returns reaches the
store without passing one of the three validators below. Each validator
returns what it kept *and* a list of rejections with a machine-readable
reason, so a night's log shows exactly why a proposal was dropped.

All three are pure functions (no I/O, no network), which is what makes them
cheap to test exhaustively.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

# Closed vocabulary. Anything else is rejected, never mapped or guessed.
LINK_KINDS = (
    "same_root_cause",   # both problems share the same underlying cause
    "same_pattern",      # both are solved by the same kind of fix
    "contradicts",       # the two articles give incompatible advice / claims
    "generalizes",       # the subject is the general case of the candidate
    "chain",             # the subject leads to / prepares the candidate
)
ROUTE_STATUSES = ("draft", "validated", "rejected")
REEVAL_VERDICTS = ("confirm", "correct", "delete")

MIN_STRENGTH = 0.5          # proposals below this are noise
MAX_LINKS_PER_SUBJECT = 4   # the prompt asks for 0-4; extra ones are cut, not trusted
RATIONALE_MAX = 300
ROUTE_STEPS_MIN, ROUTE_STEPS_MAX = 2, 6

_REF = re.compile(r"#(\d+)\b")


@dataclass
class Result:
    kept: list = field(default_factory=list)
    rejected: list = field(default_factory=list)   # [(reason, raw_item)]

    def reject(self, reason: str, item):
        self.rejected.append((reason, item))


def _as_int(v):
    """Strict integer: rejects bools, floats with a fractional part, and strings.
    Models routinely answer "12" or 12.0 or "#12"; we do not guess."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return None


def _as_strength(v):
    """Finite number in [0, 1]. Out-of-range values are rejected, not clamped:
    a model that answers 1.7 or 85 has not understood the scale, and clamping
    would turn that misunderstanding into a maximal-confidence link."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    if not math.isfinite(v) or v < 0.0 or v > 1.0:
        return None
    return v


def _text(v, limit):
    if not isinstance(v, str):
        return None
    s = " ".join(v.split())
    return s[:limit] if s else None


def validate_links(raw, *, subject_id: int, candidate_ids, known_article_ids,
                   already_linked=(), model_label: str = "",
                   min_strength: float = MIN_STRENGTH) -> Result:
    """Validate a link proposal ``{"links": [{dst_id, kind, strength, rationale}]}``.

    A link is kept only if:
      * the payload has the expected shape;
      * ``dst_id`` is a strict integer, one of the candidates shown to the
        model, an existing article, and not the subject itself;
      * ``kind`` is in the closed set;
      * ``strength`` is a finite number in [0, 1] and >= ``min_strength``;
      * ``rationale`` is a non-empty string;
      * the pair was not already linked before the prompt (any kind, any
        direction): re-proposing known pairs every night produced duplicates
        in the original system;
      * it is not a duplicate of another link in the same answer (same
        dst + kind: the strongest wins);
      * at most MAX_LINKS_PER_SUBJECT survive (strongest first).
    """
    res = Result()
    if not isinstance(raw, dict) or not isinstance(raw.get("links"), list):
        res.reject("bad_shape", raw)
        return res
    candidates = set(candidate_ids)
    known = set(known_article_ids)
    linked = set(already_linked)
    best: dict[tuple, dict] = {}
    for item in raw["links"]:
        if not isinstance(item, dict):
            res.reject("bad_item", item)
            continue
        dst = _as_int(item.get("dst_id"))
        if dst is None:
            res.reject("dst_not_int", item)
            continue
        if dst == subject_id:
            res.reject("self_link", item)
            continue
        if dst not in known:
            res.reject("unknown_article", item)
            continue
        if dst not in candidates:
            res.reject("not_a_candidate", item)
            continue
        if dst in linked:
            res.reject("already_linked", item)
            continue
        kind = item.get("kind")
        if kind not in LINK_KINDS:
            res.reject("unknown_kind", item)
            continue
        strength = _as_strength(item.get("strength"))
        if strength is None:
            res.reject("bad_strength", item)
            continue
        if strength < min_strength:
            res.reject("too_weak", item)
            continue
        rationale = _text(item.get("rationale"), RATIONALE_MAX)
        if rationale is None:
            res.reject("no_rationale", item)
            continue
        link = {"src_id": subject_id, "dst_id": dst, "kind": kind,
                "strength": round(strength, 2), "rationale": rationale,
                "model_label": model_label}
        key = (dst, kind)
        if key in best:
            loser = min(best[key], link, key=lambda x: x["strength"])
            best[key] = max(best[key], link, key=lambda x: x["strength"])
            res.reject("duplicate_in_answer", loser)
            continue
        best[key] = link
    ranked = sorted(best.values(), key=lambda x: -x["strength"])
    res.kept = ranked[:MAX_LINKS_PER_SUBJECT]
    for extra in ranked[MAX_LINKS_PER_SUBJECT:]:
        res.reject("over_limit", extra)
    return res


def validate_route(raw, *, cluster, model_label: str = "") -> Result:
    """Validate a route synthesis ``{title, problem, steps[], rationale}`` for a
    given cluster of article ids. Kept as ``Result.kept == [route]`` or nothing.

    Rules: non-empty title and problem; 2-6 non-empty string steps; every
    ``#<id>`` cited anywhere in the route must belong to the cluster (a route
    that cites an article outside its cluster is hallucinating structure);
    at least one step must cite a cluster article."""
    res = Result()
    if not isinstance(raw, dict):
        res.reject("bad_shape", raw)
        return res
    title = _text(raw.get("title"), 200)
    problem = _text(raw.get("problem"), 500)
    rationale = _text(raw.get("rationale"), 500) or ""
    steps_raw = raw.get("steps")
    if title is None:
        res.reject("no_title", raw)
        return res
    if problem is None:
        res.reject("no_problem", raw)
        return res
    if not isinstance(steps_raw, list):
        res.reject("bad_steps", raw)
        return res
    steps = [_text(s, 300) for s in steps_raw]
    if any(s is None for s in steps):
        res.reject("bad_steps", raw)
        return res
    if not ROUTE_STEPS_MIN <= len(steps) <= ROUTE_STEPS_MAX:
        res.reject("step_count", raw)
        return res
    members = set(cluster)
    cited = {int(m) for s in [title, problem, rationale, *steps] for m in _REF.findall(s)}
    if cited - members:
        res.reject("cites_outside_cluster", raw)
        return res
    if not any(_REF.search(s) for s in steps):
        res.reject("no_citation", raw)
        return res
    res.kept = [{"title": title, "problem": problem, "steps": steps,
                 "article_ids": sorted(members), "rationale": rationale,
                 "model_label": model_label}]
    return res


def validate_reeval(raw, *, link: dict, model_label: str = "",
                    min_strength: float = MIN_STRENGTH) -> Result:
    """Turn a re-evaluation verdict on an existing link into link writes.

    * ``confirm`` / ``correct`` with strength >= min_strength: the link is
      rewritten (relabelled with the reviewing model). If the kind changed,
      the old (src, dst, kind) row is set to strength 0 so the purge removes
      it — through the store, hence with history.
    * ``delete``, or a strength below threshold: the existing row is set to 0.
    * Anything unreadable: nothing is written; ``Result.rejected`` says why
      (the caller puts the link to rest for a while).
    """
    res = Result()
    if not isinstance(raw, dict):
        res.reject("bad_shape", raw)
        return res
    verdict, kind = raw.get("verdict"), raw.get("kind")
    strength = _as_strength(raw.get("strength"))
    rationale = _text(raw.get("rationale"), RATIONALE_MAX) or ""
    if verdict not in REEVAL_VERDICTS:
        res.reject("unknown_verdict", raw)
        return res
    if kind not in LINK_KINDS:
        res.reject("unknown_kind", raw)
        return res
    if strength is None:
        res.reject("bad_strength", raw)
        return res
    base = {"src_id": link["src_id"], "dst_id": link["dst_id"], "model_label": model_label}
    if verdict == "delete" or strength < min_strength:
        res.kept = [dict(base, kind=link["kind"], strength=0.0,
                         rationale=("rejected at re-evaluation: " + rationale)[:RATIONALE_MAX])]
        return res
    res.kept = [dict(base, kind=kind, strength=round(strength, 2), rationale=rationale)]
    if kind != link["kind"]:
        res.kept.append(dict(base, kind=link["kind"], strength=0.0,
                             rationale=f"requalified as {kind} at re-evaluation"))
    return res
