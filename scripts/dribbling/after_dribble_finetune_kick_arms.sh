#!/usr/bin/env bash
# Wait for the foot-only dribble fine-tune to end, set its policy aside, then
# fine-tune the standing kick with the quieter-arms terms. Meant to run in its
# own tmux session.
set -uo pipefail
cd "$(dirname "$0")/../.."
log=train_k1_dribble_finetune2.log

echo "[$(date +%H:%M)] waiting for tmux session 'dribble' to finish"
while tmux has-session -t "=dribble" 2>/dev/null; do sleep 60; done

metric() { grep -a "$1" "$log" | tail -50 | awk '{s+=$NF} END {if (NR) printf "%.3f", s/NR; else print "nan"}'; }
last_iter=$(grep -a "Learning iteration" "$log" | tail -1 | grep -o "[0-9]*/[0-9]*")
summary="ball speed along command $(metric "Metrics/ball_speed_along_cmd_mean") m/s, episode length $(metric "Mean episode length"), leg-touch share $(metric "Metrics/ball_velocity/leg_touch"), arm penalty $(metric "Episode_Reward/arm_posture")"
run_dir=$(ls -dt logs/rsl_rl/k1_dribble/*/ | head -1)
ckpt=$(ls -t "$run_dir"model_*.pt | head -1)
dest=policies/k1_dribble_v4_feet_only
mkdir -p "$dest"
cp "$ckpt" "$dest/"
cp "$run_dir"*.onnx "$dest/" 2>/dev/null
cp -r "$run_dir"params "$dest/" 2>/dev/null
cp "$log" "$dest/train.log"
{
  echo "Booster K1 dribbling, fine-tuned from k1_dribble_v2_symmetric_iter16000 with foot-only ball rewards and the arm-posture penalty, on the NUSim ball (78.5 mm, 290 g)."
  echo "Saved: $(date). Source run $run_dir, checkpoint $(basename "$ckpt"), last iteration $last_iter"
  echo "Last-50-iteration means: $summary"
  echo "Play: uv run play Mjlab-Dribble-Flat-Booster-K1 --checkpoint-file $dest/$(basename "$ckpt") --viewer native"
} > "$dest/README.txt"
echo "[$(date +%H:%M)] dribble saved to $dest at $last_iter: $summary"

echo "[$(date +%H:%M)] starting the kick quieter-arms fine-tune"
tmux new-session -d -s kick "cd $(pwd) && uv run train Mjlab-Kick-Flat-Booster-K1 --env.scene.num-envs 8192 --agent.resume True --agent.load-run 2026-11-15_19-47-18 --agent.load-checkpoint model_11999.pt --agent.max-iterations 2000 2>&1 | tee $(pwd)/train_k1_kick_arms.log"
echo "[$(date +%H:%M)] kick fine-tune launched in tmux session 'kick'"
