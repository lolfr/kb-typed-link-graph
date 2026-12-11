#!/usr/bin/env bash
# Rebuild the bundled example graph from scratch, offline (scripted model answers).
# Usage: examples/run_example.sh            (from the repository root)
set -euo pipefail
cd "$(dirname "$0")/.."
out=examples/output
db=$(mktemp -d)/example.sqlite
mkdir -p "$out"
kb() { python3 -m kbgraph --db "$db" "$@"; }

kb load examples/corpus
kb run --script examples/scripts/night1.json --now 2026-02-21T03:30:00Z            > "$out/night1.log"
kb route-status 1 validated                                                        > /dev/null   # human review
kb run --script examples/scripts/night2.json --now 2026-03-25T03:30:00Z \
       --limit 3 --reeval-label model-a --reeval 6                                 > "$out/night2.log"
kb history                     > "$out/history.txt"
kb routes                      > "$out/routes.txt"
kb see-also 2 8                > "$out/see_also.json"
kb export --format json        > "$out/graph.json"
kb export --format mermaid     > "$out/graph.mmd"
kb export --format dot         > "$out/graph.dot"
echo "example rebuilt in $out/"
