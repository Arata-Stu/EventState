#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
python=python3
if [[ -x env/bin/python ]]; then python=env/bin/python; fi
mode=execute
for arg in "$@"; do
    case "$arg" in
        --execute|--follow|--watch|--status|--preflight|--plan|--help|-h) mode=selected ;;
    esac
done
if [[ "$mode" == execute ]]; then
    exec "$python" -u -m tools.run_long_sequence --execute "$@"
fi
exec "$python" -u -m tools.run_long_sequence "$@"
