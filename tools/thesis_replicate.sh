#!/usr/bin/env bash
# Thesis replication entry point (docs/forecast/thesis/REPLICATION.md).
#
#   tools/thesis_replicate.sh list                         every experiment config: id, kind, dataset, dev or final
#   tools/thesis_replicate.sh run <config id> [--out DIR]  a DEVELOPMENT run (never opens a reserved period)
#   tools/thesis_replicate.sh run-final <final config id> --allow-final [--second-opening] [--out DIR]
#                                                          OPENS the reserved period (writes the opening record and a
#                                                          ledger line first). Refused without --allow-final, and
#                                                          refused when the ledger already holds an opening of the same
#                                                          experiment unless --second-opening is given (report it as such).
#   tools/thesis_replicate.sh verify <run dir>             re-hash a run's manifest, outputs and inputs
#   tools/thesis_replicate.sh verify-all                   verify every directory under $THESIS_DATA_DIR/runs
#   tools/thesis_replicate.sh test                         the worker test suite (no network, no data needed for most)
#
# Environment: THESIS_PYTHON (default: python3 on PATH), THESIS_DATA_DIR (default: ./thesis-data).
# API keys are removed from the environment of every run.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${THESIS_PYTHON:-python3}"
DATA="${THESIS_DATA_DIR:-$ROOT/thesis-data}"
CFG="forecast_worker/experiments/configs"
SAFE=(env -u TYPESAFE_API_KEY -u ANTHROPIC_API_KEY -u OPENAI_API_KEY -u DEEPSEEK_API_KEY -u RQ4_ALLOW_PAID -u RQ4_KEY_FILE
      HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 THESIS_DATA_DIR="$DATA")

usage() { sed -n '2,16p' "$0"; exit 2; }
[[ $# -ge 1 ]] || usage
cmd="$1"; shift

case "$cmd" in
  list)
    "$PY" - "$CFG" <<'PY'
import json, sys
from pathlib import Path
for p in sorted(Path(sys.argv[1]).glob("*.json")):
    c = json.loads(p.read_text())
    role = "FINAL (reserved period)" if p.stem.startswith("final_") else "development"
    print(f"{p.stem:48s} {c.get('kind', 'accuracy'):18s} {c.get('dataset', {}).get('id', '-'):18s} {role}")
PY
    ;;
  run)
    [[ $# -ge 1 ]] || usage
    id="$1"; shift
    for a in "$@"; do [[ "$a" == "--final" ]] && { echo "refused: use run-final <final config id> --allow-final to open a reserved period" >&2; exit 1; }; done
    [[ "$id" == final_* ]] && { echo "refused: $id is a final config; use run-final (it opens the reserved period)" >&2; exit 1; }
    [[ -f "$CFG/$id.json" ]] || { echo "no config $CFG/$id.json" >&2; exit 1; }
    "${SAFE[@]}" "$PY" -m forecast_worker.experiments run "$CFG/$id.json" "$@"
    ;;
  run-final)
    [[ $# -ge 1 ]] || usage
    id="$1"; shift
    allow=0; second=0; rest=()
    for a in "$@"; do
      case "$a" in --allow-final) allow=1 ;; --second-opening) second=1 ;; --final) ;; *) rest+=("$a") ;; esac
    done
    [[ "$id" == final_* && -f "$CFG/$id.json" ]] || { echo "refused: run-final takes a final_* config id" >&2; exit 1; }
    [[ $allow -eq 1 ]] || { echo "refused: opening a reserved period needs --allow-final (FINAL_PLAN.md: each final config is opened once)" >&2; exit 1; }
    name="$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['name'])" "$CFG/$id.json")"
    ledger="${THESIS_FINAL_LEDGER:-$DATA/FINAL_EVALUATION_OPENINGS.jsonl}"
    if [[ -f "$ledger" ]] && grep -q "/$name-" "$ledger" && [[ $second -eq 0 ]]; then
      echo "refused: $ledger already records an opening of $name; a second opening needs --second-opening and must be reported as such" >&2
      exit 1
    fi
    "${SAFE[@]}" "$PY" -m forecast_worker.experiments run "$CFG/$id.json" --final "${rest[@]+"${rest[@]}"}"
    ;;
  verify)
    [[ $# -eq 1 ]] || usage
    "$PY" -m forecast_worker.experiments verify "$1"
    ;;
  verify-all)
    rc=0
    for d in "$DATA"/runs/*/; do
      if out="$("$PY" -m forecast_worker.experiments verify "$d" 2>&1)"; then echo "ok    $(basename "$d")"; else echo "FAIL  $(basename "$d")"; echo "$out" | sed 's/^/      /'; rc=1; fi
    done
    exit $rc
    ;;
  test)
    "${SAFE[@]}" "$PY" -m pytest -q forecast_worker/tests -W ignore
    ;;
  *) usage ;;
esac
