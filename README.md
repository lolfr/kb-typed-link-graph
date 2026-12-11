# kb-typed-link-graph

[![tests](https://github.com/lolfr/kb-typed-link-graph/actions/workflows/tests.yml/badge.svg)](https://github.com/lolfr/kb-typed-link-graph/actions/workflows/tests.yml)

Every night a local LLM reads a personal technical knowledge base and proposes **typed links**
between articles. Deterministic code accepts or rejects each proposal before anything is stored.

This is a standalone extract of "J-Space", a component of a personal homelab ("lifeOS").
The production version runs on a self-hosted knowledge service. Here it runs on a single SQLite
file, so you can read it, test it and run it without the rest of the infrastructure.

## Why this exists

The knowledge base holds a few hundred short write-ups: incident notes, how-tos and gotchas.
Full-text search finds an article when you already know which words to type. It does not tell you
that two incidents months apart had the same root cause, or that an old note contradicts a newer
one. A model can see those relations. A model also invents relations, inflates its confidence and
answers in a format that is almost right. This project splits the work: the model proposes, the
code decides, and humans review the parts that matter.

## What it demonstrates

- **A closed vocabulary.** There are five link types: `same_root_cause`, `same_pattern`,
  `contradicts`, `generalizes` and `chain`. Anything else is rejected. Nothing is mapped or
  guessed.
- **Grounded proposals.** The model never sees the whole corpus. A full-text search (FTS5,
  bm25) preselects at most five candidates per subject, and a link may only point to one of
  them. That makes every answer checkable.
- **Strict validation that runs offline.** `kbgraph/validate.py` is pure functions with a
  machine-readable reason for every rejection: `dst_not_int`, `self_link`, `unknown_article`,
  `not_a_candidate`, `already_linked`, `unknown_kind`, `bad_strength`, `too_weak`,
  `no_rationale`, `duplicate_in_answer`, `over_limit`, plus route rules
  (`cites_outside_cluster`, `step_count`…). The tests run with no network and no model.
- **Articles are never modified.** Links and routes live in their own tables. Every link write
  goes through one function that also appends to `links_history` (`created`, `modified` with
  before/after values, `purged`). That history is what made it possible to measure how often an
  older model's links were wrong.
- **Routes.** When a group of articles is strongly linked, the model writes a "route": a
  reusable procedure that no single article contains. Routes are stored as `draft` and a human
  validates or rejects them.
- **Re-evaluation.** A newer model re-reads the links an older model wrote. It confirms them,
  requalifies them, or sets them to zero so the purge removes them. Every step is recorded in
  the history.
- **Model-agnostic client.** Any OpenAI-compatible endpoint works (llama.cpp, Ollama, vLLM, a
  hosted API). The client tries constrained decoding with `json_schema` first. If that fails it
  falls back to the schema-in-prompt approach.

## Architecture

```mermaid
flowchart LR
    subgraph night["nightly run (cron)"]
      S[pick subjects<br/>recent + least linked,<br/>21-day rotation] --> C[FTS5 candidates<br/>excluding already-linked]
      C --> P[link prompt] --> M[(local LLM<br/>OpenAI-compatible)]
      M --> V{validate.py<br/>closed types, grounding,<br/>no self-link, strength scale}
      V -- kept --> W[upsert_links<br/>+ links_history]
      V -- rejected --> L[log with reason]
      W --> R[strong ego-neighbourhoods<br/>not yet covered] --> M
      M --> VR{validate_route} --> RT[(routes: draft)]
      W --> PU[purge weak links > 30 d<br/>historised]
    end
    A[(articles<br/>read-only)] --> S
    A --> C
    RT --> H[human review<br/>validated / rejected]
    W --> Q[see_also: neighbours<br/>+ best route next to<br/>search results]
    H --> Q
```

| Module | Role |
|---|---|
| `kbgraph/validate.py` | The deterministic gate: links, routes, re-evaluation verdicts. |
| `kbgraph/store.py` | SQLite schema; the only writer of `links` (always with history). |
| `kbgraph/search.py` | FTS5 candidate preselection. |
| `kbgraph/prompts.py` | Prompts and JSON schemas. |
| `kbgraph/llm.py` | OpenAI-compatible client and a scripted client for offline runs. |
| `kbgraph/pipeline.py` | One nightly pass: links, re-evaluation, routes, purge. |
| `kbgraph/graph.py` | Read side (`see_also`) and exports (JSON, Mermaid, Graphviz). |

## Results from the production system

All figures come from the project's own logs and reports. The corpus is the author's private
knowledge base, so no article content is reproduced here.

**What went wrong before the repair.** Measured on 2026-09-25, after 68 nights:

- 844 links, 128 of them duplicate pairs: the same pair was proposed again every night.
  → Already-linked articles are now excluded from the candidates, and the validator rejects
  `already_linked`.
- The model used until late September (Qwen2.5 14B) scored nearly every link at 0.85. 459 of the 468
  links strong enough to be shown came from it, and the strength-based purge never removed
  anything. → Out-of-scale strengths are rejected, and the old links get a re-evaluation pass.
- Route synthesis used connected components of 3 to 6 articles. The graph **percolated** into
  one component covering 388 of 390 articles, so no route was produced between early August and
  late September. → Routes now come from ego-neighbourhoods (strong edges ≥ 0.85) with a
  Jaccard overlap check against existing routes. The first dry run after the change produced 3
  new routes.
- The graph had no readers yet. It now feeds "see also" and "route" suggestions next to search
  results in a chat assistant and a mobile app.

**Re-evaluation trial**: a dry run on 8 links from the old model gave 3 deletions,
4 requalifications and 1 confirmation.

**Human review of routes** (2026-10-08): 58 draft routes were triaged by hand. 43 were
validated and 15 rejected. Of the rejected routes, 11 came from the old 14B model and 4 from the
current model.

**Model bench** (fixed set of 40 link subjects, 8 known links to re-evaluate and 3 routes;
temperature 0, `json_schema`). The resident mixture-of-experts model was compared with two dense
models on the same GPU host:

| | Gemma 4 26B-A4B (MoE, resident) | Qwen3.8 27B (dense) | Muse-Glimmer 30B (dense) |
|---|---|---|---|
| Valid JSON | 54/54 | 51/54 | 54/54 |
| Links kept by the validator / proposed | 93/93 | 89/89 | 68/72 |
| Median strength of kept links | 0.8 | 0.9 | 0.7 |
| Tokens/s per request (median) | 11.8 | 1.2 | 1.6 |
| Batch duration (s) | 626 | 3 625 | 4 226 |
| Same pair as Gemma / same pair and same type | — | 76/89 · 51/89 | 59/68 · 36/68 |
| Blind human review, 20 links each (correct / debatable / wrong) | 16 / 3 / 0 (1 unanswered) | 17 / 2 / 1 | 16 / 4 / 1 (+1 marked both) |

The switching criterion was set before the bench: the challenger had to do at least as well in
the blind review and produce a more spread-out strength distribution. No dense model met it.
Quality was about the same (16 or 17 correct out of 20 for each model), and a dense model would
have needed the GPU to itself for one to two hours a night. The resident model was kept.

The bench also turned up three problems in the model stack:

- One dense model's chat template ignored the usual "thinking off" switch and needed its own
  reasoning-strength parameter.
- Its llama.cpp parser silently ignored `response_format: json_schema` until an upstream fix
  was cherry-picked.
- A reasoning-strength sweep on the same model (low, medium, high) doubled, then multiplied by
  4.6, the median latency. Kept links went from 68 to 72, and 3 of 40 answers were truncated at
  "high". The low setting was enough.

## Running it

Requires Python ≥ 3.10. Standard library only (SQLite with FTS5). `pytest` is needed for the
tests.

```sh
# offline example: 14 fictional homelab articles, two "nights" of scripted answers
examples/run_example.sh
cat examples/output/night1.log      # what was proposed, kept, rejected and why
cat examples/output/routes.txt
cat examples/output/graph.mmd       # paste into any Mermaid renderer

# tests (no network)
python3 -m pytest -q
```

With a real model, point the client at any OpenAI-compatible server:

```sh
export KBGRAPH_LLM_BASE_URL=http://localhost:8080/v1   # llama-server, Ollama (/v1), vLLM...
export KBGRAPH_LLM_MODEL=your-model-name
export KBGRAPH_LLM_API_KEY=...        # only if the server requires one
export KBGRAPH_DB=kb.sqlite

python3 -m kbgraph load path/to/markdown/articles
python3 -m kbgraph run --dry-run                 # see what would be written
python3 -m kbgraph run                           # one nightly pass
python3 -m kbgraph run --reeval-label old-model --reeval 30
python3 -m kbgraph routes --status draft
python3 -m kbgraph route-status 3 validated
python3 -m kbgraph see-also 12 40                # neighbours + route for search hits
python3 -m kbgraph history --article 12
python3 -m kbgraph export --format mermaid
```

Articles are Markdown files with a small front-matter block (`id`, `title`, `tags`, optional
`updated`). See `examples/corpus/`.

### The bundled example

The 14 articles in `examples/corpus/` and the model answers in `examples/scripts/` are
**hand-written**. No model produced them. They let the full pipeline run offline and
reproducibly. Several answers are deliberately invalid so the log shows the validator at work:
a self-link, an unknown type, a string id, a strength of 1.7, a link to an article that was not a
candidate, a duplicate. Night 1 proposes 17 links, keeps 10 and writes 2 routes, one of which a
human then validates. Night 2 runs 32 days later under a different model label. It re-evaluates
6 links (3 confirmed, 1 requalified, 1 deleted, 1 unreadable and set aside for 14 days), and the
purge removes the two links that were set to zero. The output is in `examples/output/`.

## Status & limitations

- **This is an extract.** In production the graph lives in the tables of a self-hosted
  knowledge service (Flask + MariaDB). Writes go through a small wrapper so the service's API
  token never leaves its container. The model is reached through a private LLM router, and a
  GPU job arbiter grants the batch a time slot at night. Humans review routes from a chat
  assistant. All of that is replaced here by a SQLite file, an environment-configured client and
  a CLI.
- **The validator is stricter than the production one.** The production batch already checked
  candidates, the closed type set and the 0.5 threshold, and excluded already-linked pairs.
  It *clamped* out-of-range strengths. This version rejects them, rejects duplicates within one
  answer, caps an answer at 4 links, and rejects routes that cite articles outside their cluster
  or cite none. These additions are covered by tests but have not been run against the
  production corpus.
- **Prompts are translated** from French. They have not been re-benchmarked in English.
- **The example graph is illustrative.** It comes from scripted answers, not from a model run.
- Candidate preselection is lexical (FTS5), so two related articles that share no words will
  never be shown to the model together. Embeddings would help, but they were not part of the
  original.
- No concurrency control: a single nightly writer is assumed.

## License

Copyright (C) 2026 Laurent.
Licensed under the GNU Affero General Public License v3.0 or later. See [LICENSE](LICENSE).
