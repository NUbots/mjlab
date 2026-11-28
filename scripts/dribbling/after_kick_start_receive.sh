#!/usr/bin/env bash
# Wait for the kick tmux session to end, then start receive training.
set -uo pipefail
cd "$(dirname "$0")/../.."
echo "[$(date +%H:%M)] waiting for tmux session 'kick' to finish"
while tmux has-session -t "=kick" 2>/dev/null; do sleep 30; done
tmux new-session -d -s receive "cd $(pwd) && uv run train Mjlab-Receive-Flat-Booster-K1 --env.scene.num-envs 8192 2>&1 | tee $(pwd)/train_k1_receive.log"
echo "[$(date +%H:%M)] receive training launched in tmux session 'receive'"
