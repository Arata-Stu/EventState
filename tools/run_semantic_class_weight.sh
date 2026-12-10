#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
exec bash tools/run_semantic_joint.sh --class-weight-study "$@"
