#!/usr/bin/env bash
# Matched base, intra, cross and combined losses on a final-layer residual LSTM.
exec bash "$(dirname -- "$0")/run_b3_skip.sh" --relation-loss-suite "$@"
