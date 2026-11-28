#!/usr/bin/env bash
# 2026-11-21: after our own walk (Mjlab-Walk-Flat-Booster-K1, v1, from scratch)
# finishes, test its later checkpoints on twist tracking.
set -uo pipefail
cd "$(dirname "$0")/../.."
while tmux has-session -t walk 2>/dev/null; do sleep 60; done
if grep -a -q Traceback train_k1_walk_v1.log; then echo "FAILED"; grep -a -A12 Traceback train_k1_walk_v1.log | tail -14; exit 1; fi
RUN=$(ls -dt logs/rsl_rl/k1_walk/2*/ | head -1)
echo "[$(date +%H:%M)] testing $RUN"
uv run python scripts/dribbling/check_own_walk.py $(ls -v "$RUN"model_*.pt | tail -5) 2>&1 | grep -a "^RESULT"
echo "[$(date +%H:%M)] done"
