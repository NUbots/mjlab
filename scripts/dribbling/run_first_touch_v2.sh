#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/../.."
echo "[$(date +%H:%M)] starting directional first touch v2 (tighter direction reward) from v1"
tmux new-session -d -s train "cd $(pwd) && uv run train Mjlab-FirstTouch-Flat-Booster-K1 --env.scene.num-envs 8192 --agent.resume True --agent.load-run from_v1 --agent.load-checkpoint model_20496.pt --agent.max-iterations 3000 2>&1 | tee $(pwd)/train_k1_first_touch2.log"
sleep 120
while tmux has-session -t "=train" 2>/dev/null; do sleep 60; done
run_dir=$(ls -dt logs/rsl_rl/k1_first_touch/2*/ | head -1)
ckpt=$(ls -t "$run_dir"model_*.pt | head -1)
dest=policies/k1_first_touch_v2
mkdir -p "$dest"; cp "$ckpt" "$dest/"; cp "$run_dir"*.onnx "$dest/" 2>/dev/null; cp -r "$run_dir"params "$dest/" 2>/dev/null; cp train_k1_first_touch2.log "$dest/train.log"
echo "K1 directional first touch v2: v1 fine-tuned with a tighter, heavier direction reward. Source $run_dir $(basename "$ckpt"). Saved $(date)." > "$dest/README.txt"
echo "[$(date +%H:%M)] saved to $dest"
uv run python scripts/dribbling/check_first_touch.py Mjlab-FirstTouch-Flat-Booster-K1 "$dest/$(basename "$ckpt")" 2>&1 | grep -a "^RESULT"
echo "[$(date +%H:%M)] done"
