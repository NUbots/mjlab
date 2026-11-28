#!/usr/bin/env bash
# After the no-spin queue: fine-tune the first-time pass to hold its heading
# after the pass.
set -uo pipefail
cd "$(dirname "$0")/../.."
echo "[$(date +%H:%M)] waiting for the no-spin queue (chain17)"
while tmux has-session -t "=chain17" 2>/dev/null; do sleep 60; done
src=policies/k1_first_touch_pass_v3/model_28493.pt
rm -rf logs/rsl_rl/k1_first_touch_pass/from_v3; mkdir -p logs/rsl_rl/k1_first_touch_pass/from_v3; cp "$src" logs/rsl_rl/k1_first_touch_pass/from_v3/
echo "[$(date +%H:%M)] starting the hold-heading pass fine-tune"
tmux new-session -d -s train "cd $(pwd) && uv run train Mjlab-FirstTouchPass-Flat-Booster-K1 --env.scene.num-envs 8192 --agent.resume True --agent.load-run from_v3 --agent.load-checkpoint model_28493.pt --agent.max-iterations 1500 2>&1 | tee $(pwd)/train_k1_first_touch_pass4.log"
sleep 120
while tmux has-session -t "=train" 2>/dev/null; do sleep 60; done
run_dir=$(ls -dt logs/rsl_rl/k1_first_touch_pass/2*/ | head -1)
ckpt=$(ls -t "$run_dir"model_*.pt | head -1)
dest=policies/k1_first_touch_pass_v4_hold
mkdir -p "$dest"; cp "$ckpt" "$dest/"; cp "$run_dir"*.onnx "$dest/" 2>/dev/null; cp -r "$run_dir"params "$dest/" 2>/dev/null; cp train_k1_first_touch_pass4.log "$dest/train.log"
echo "K1 first-time pass: v3 fine-tuned to hold its heading after the pass. Source $run_dir $(basename "$ckpt"). Saved $(date)." > "$dest/README.txt"
echo "[$(date +%H:%M)] saved to $dest"
uv run python scripts/dribbling/check_turn_after.py Mjlab-FirstTouchPass-Flat-Booster-K1 "$dest/$(basename "$ckpt")" 2>&1 | grep -a "^RESULT"
uv run python scripts/dribbling/check_first_touch.py Mjlab-FirstTouchPass-Flat-Booster-K1 "$dest/$(basename "$ckpt")" 2>&1 | grep -a "^RESULT"
echo "[$(date +%H:%M)] done"
