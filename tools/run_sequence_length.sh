#!/usr/bin/env bash
# Matched 16/32-window continuation study, z/h Semantic and same-head resets.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."

python=python3
if [[ -x env/bin/python ]]; then python=env/bin/python; fi
args=("$@")
mode=execute
for arg in "${args[@]}"; do
    case "$arg" in
        --follow|--watch|--status|--preflight|--execute|--help|-h) mode=selected ;;
        --plan) mode=plan ;;
    esac
done
if [[ "$mode" == execute ]]; then
    args=(--execute "${args[@]}")
elif [[ "$mode" == plan ]]; then
    args=()
    for arg in "$@"; do [[ "$arg" == --plan ]] || args+=("$arg"); done
fi
exec "$python" -u -m tools.run_sequence_length "${args[@]}"
