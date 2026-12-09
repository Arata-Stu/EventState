#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
python=python3
if [[ -x env/bin/python ]]; then python=env/bin/python; fi
args=("$@")
mode=execute
for arg in "${args[@]}"; do
    case "$arg" in
        --follow|--watch|--status|--preflight|--execute|--plan|--help|-h) mode=selected ;;
    esac
done
if [[ "$mode" == execute ]]; then
    args=(--execute "${args[@]}")
fi
exec "$python" -u -m tools.run_semantic_joint "${args[@]}"
