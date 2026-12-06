#!/usr/bin/env bash
# Eight z-only Semantic probes using completed Stage 1 checkpoints.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."

mode=run
case "${1:-}" in
    --follow|--watch|--status|--preflight) mode=${1#--}; shift ;;
    -h|--help)
        echo "Usage: bash tools/run_encoder_only_semantic.sh [--follow|--watch|--status|--preflight] [0,1,2]"
        echo "Stage 1 is reused; only eight z-only Semantic conditions are trained."
        exit 0 ;;
esac
if (( $# > 1 )); then
    echo "Expected one comma-separated GPU list" >&2
    exit 2
fi
gpus=${1:-0,1,2}
progress_python=python3
if [[ -x env/bin/python ]]; then
    progress_python=env/bin/python
fi
case "$mode" in
    follow) exec "$progress_python" -u -m tools.encoder_only_semantic_progress --follow --gpus "$gpus" ;;
    watch) exec "$progress_python" -u -m tools.encoder_only_semantic_progress --watch --gpus "$gpus" ;;
    status) exec "$progress_python" -u -m tools.encoder_only_semantic_progress --gpus "$gpus" ;;
esac
if [[ ! -x env/bin/python ]]; then
    echo "Server virtual environment env/bin/python is missing." >&2
    exit 1
fi
export PATH="$PWD/env/bin:$PATH"
if [[ "$mode" == preflight ]]; then
    exec env/bin/python -u tools/run_encoder_only_semantic.py --gpus "$gpus" --preflight
fi

env/bin/python -m pytest -q tests/test_encoder_only_features_server.py \
    tests/test_encoder_only_semantic_provenance_server.py
python3 -u -m tools.encoder_only_semantic_progress --watch --interval 60 --parent-pid "$$" --gpus "$gpus" &
monitor_pid=$!
stop_monitor() {
    kill "$monitor_pid" 2>/dev/null || true
    wait "$monitor_pid" 2>/dev/null || true
}
trap stop_monitor EXIT
env/bin/python -u tools/run_encoder_only_semantic.py --gpus "$gpus" --execute
