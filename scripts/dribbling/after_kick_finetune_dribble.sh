#!/usr/bin/env bash
# Wait for the kick training tmux session to end, set its final policy aside,
# then fine-tune the dribble policy (arm posture, NUSim ball) from its final
# checkpoint. Meant to run in its own tmux session.
set -uo pipefail
cd "$(dirname "$0")/../.."

echo "[$(date +%H:%M)] waiting for tmux session 'kick' to finish"
while tmux has-session -t "=kick" 2>/dev/null; do sleep 60; done

run_dir=$(ls -dt logs/rsl_rl/k1_kick/*/ | head -1)
ckpt=$(ls -t "$run_dir"model_*.pt | head -1)
last_iter=$(grep -a "Learning iteration" train_k1_kick.log | tail -1 | grep -o "[0-9]*/[0-9]*")
dest=policies/k1_kick_v2_inside_foot
mkdir -p "$dest"
cp "$ckpt" "$dest/"
cp "$run_dir"*.onnx "$dest/" 2>/dev/null
cp -r "$run_dir"params "$dest/" 2>/dev/null
cp train_k1_kick.log "$dest/train.log"
{
  echo "Booster K1 standing kick (inside-of-foot, kick direction to +-135 deg), task Mjlab-Kick-Flat-Booster-K1"
  echo "NUSim ball (78.5 mm, 290 g), mirror symmetry on."
  echo "Saved: $(date)"
  echo "Source run: $run_dir"
  echo "Checkpoint: $(basename "$ckpt")"
  echo "Last logged iteration: $last_iter"
  echo "Play: uv run play Mjlab-Kick-Flat-Booster-K1 --checkpoint-file $dest/$(basename "$ckpt") --viewer native"
} > "$dest/README.txt"
echo "[$(date +%H:%M)] kick policy saved to $dest (last iteration $last_iter)"

echo "[$(date +%H:%M)] starting dribble fine-tune"
tmux new-session -d -s dribble "cd $(pwd) && uv run train Mjlab-Dribble-Flat-Booster-K1 --env.scene.num-envs 8192 --agent.resume True --agent.load-run 2026-11-14_22-50-01 --agent.load-checkpoint model_19999.pt --agent.max-iterations 3000 2>&1 | tee $(pwd)/train_k1_dribble_finetune.log"
echo "[$(date +%H:%M)] dribble fine-tune launched in tmux session 'dribble'"
