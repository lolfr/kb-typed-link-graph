"""Prompts and JSON schemas sent to the model.

Prompts are translated from the original (French) and kept deliberately
short: the model sees one subject, at most five candidates and short excerpts.
"""
from __future__ import annotations

from .validate import LINK_KINDS, REEVAL_VERDICTS

SYSTEM = (
    "You are the weaver of a typed knowledge graph: you connect articles of a personal "
    "technical knowledge base (homelab, development, networking). Only propose links that "
    "are REAL and useful, never decorative. Answer ONLY with JSON matching the schema."
)

KIND_HELP = (
    "kinds: same_root_cause (same underlying cause) · same_pattern (same kind of fix) · "
    "contradicts (incompatible advice or claims) · generalizes (the subject is the general "
    "case of the candidate) · chain (the subject leads to or prepares the candidate)."
)

LINKS_SCHEMA = {
    "type": "object",
    "properties": {
        "links": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "dst_id": {"type": "integer"},
                    "kind": {"type": "string", "enum": list(LINK_KINDS)},
                    "strength": {"type": "number"},
                    "rationale": {"type": "string"},
                },
                "required": ["dst_id", "kind", "strength", "rationale"],
            },
        },
    },
    "required": ["links"],
}

ROUTE_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "problem": {"type": "string"},
        "steps": {"type": "array", "items": {"type": "string"}},
        "rationale": {"type": "string"},
    },
    "required": ["title", "problem", "steps", "rationale"],
}

REEVAL_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": list(REEVAL_VERDICTS)},
        "kind": {"type": "string", "enum": list(LINK_KINDS)},
        "strength": {"type": "number"},
        "rationale": {"type": "string"},
    },
    "required": ["verdict", "kind", "strength", "rationale"],
}


def snippet(text, n):
    return " ".join((text or "").split())[:n]


def link_prompt(subject: dict, candidates: list[dict]) -> str:
    lines = [
        f"SUBJECT ARTICLE #{subject['id']} \"{subject['title']}\"",
        f"tags: {' '.join(subject['tags'])}",
        snippet(subject["body"], 800), "",
        "CANDIDATES:",
    ]
    for c in candidates:
        lines.append(f"#{c['id']} \"{c['title']}\" (tags: {' '.join(c['tags'][:5])}) — "
                     + snippet(c.get("body"), 200))
    lines += [
        "",
        "Propose 0 to 4 real links between the SUBJECT and CANDIDATES (dst_id = candidate id).",
        KIND_HELP,
        "strength: your confidence 0-1. rationale: ONE precise, concrete sentence.",
        "If there is no real link: links=[].",
    ]
    return "\n".join(lines)


def route_prompt(articles: list[dict], links: list[dict]) -> str:
    lines = ["These knowledge-base articles form a linked cluster:"]
    for a in articles:
        lines.append(f"#{a['id']} \"{a['title']}\" — {snippet(a['body'], 250)}")
    lines += [
        "",
        "LINKS: " + " ; ".join(f"#{l['src_id']} -({l['kind']})-> #{l['dst_id']}" for l in links),
        "",
        "Synthesise ONE original resolution route: a reusable procedure that exists in no "
        "single article but emerges from their combination.",
        "title: short name. problem: the typical problem it solves.",
        "steps: 3 to 6 actionable steps (cite articles as #id, only articles listed above).",
        "rationale: why this combination holds together.",
    ]
    return "\n".join(lines)


def reeval_prompt(a: dict, b: dict, link: dict) -> str:
    return "\n".join([
        "An earlier model linked these two articles. It rated almost everything as strong; "
        "many of its links are decorative. Judge it STRICTLY.",
        "",
        f"ARTICLE A #{a['id']} \"{a['title']}\" (tags: {' '.join(a['tags'][:6])})",
        snippet(a["body"], 700), "",
        f"ARTICLE B #{b['id']} \"{b['title']}\" (tags: {' '.join(b['tags'][:6])})",
        snippet(b["body"], 700), "",
        f"PROPOSED LINK: A -({link['kind']})-> B, strength {link['strength']}. "
        f"Original rationale: {snippet(link.get('rationale'), 200)}",
        "",
        "verdict: confirm (real, right kind) · correct (real but another kind or strength) · "
        "delete (decorative: neighbouring topic without a real relation).",
        KIND_HELP,
        "strength: your confidence 0-1. rationale: ONE precise sentence.",
    ])
