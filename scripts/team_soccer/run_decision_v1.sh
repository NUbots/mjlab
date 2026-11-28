#!/usr/bin/env bash
# 2026-11-27: decision layer v1 in the 2D sim, curriculum stages 1-4 (1v0 ->
# 1v1 -> 2v2/3v3 -> mixed sizes up to 5v5 and uneven) against the scripted
# team. Waits for the agile walk (tmux walkball) so the GPU runs one job.
set -uo pipefail
cd "$(dirname "$0")/../.."
while tmux has-session -t walkball 2>/dev/null; do sleep 60; done
echo "[$(date +%H:%M)] training the decision layer"
uv run python scripts/team_soccer/train_decision.py --envs 4096 --iterations 20000 > train_decision_v1.log 2>&1
echo "[$(date +%H:%M)] done"
