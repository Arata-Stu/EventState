#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
python=python3
if [[ -x env/bin/python ]]; then python=env/bin/python; fi
# No implicit execute: make server GPU use explicit.
exec "$python" -u -m tools.probe_sequence_memory "$@"
