#!/usr/bin/env bash
# Two dribble fine-tunes in a row, each saved and measured separately:
#   v5: touch-cadence reward (capped), from k1_dribble_v4_feet_only;
#   v6: v5 plus steadily turning commands (curved dribbling).
# Meant to run in its own tmux session.
set -uo pipefail
cd "$(dirname "$0")/../.."

finetune() {  # name, load-run, checkpoint, log, dest, description, env-prefix
  local load_run=$1 ckpt_name=$2 log=$3 dest=$4 what=$5 prefix=$6
  echo "[$(date +%H:%M)] starting: $what"
  tmux new-session -d -s dribble "cd $(pwd) && $prefix uv run train Mjlab-Dribble-Flat-Booster-K1 --env.scene.num-envs 8192 --agent.resume True --agent.load-run $load_run --agent.load-checkpoint $ckpt_name --agent.max-iterations 3000 2>&1 | tee $(pwd)/$log"
  sleep 120
  while tmux has-session -t "=dribble" 2>/dev/null; do sleep 60; done
  local run_dir ckpt
  run_dir=$(ls -dt logs/rsl_rl/k1_dribble/*/ | head -1)
  ckpt=$(ls -t "$run_dir"model_*.pt | head -1)
  mkdir -p "$dest"
  cp "$ckpt" "$dest/"
  cp "$run_dir"*.onnx "$dest/" 2>/dev/null
  cp -r "$run_dir"params "$dest/" 2>/dev/null
  cp "$log" "$dest/train.log"
  echo "$what Motor torque-speed curves on. Source $run_dir $(basename "$ckpt"). Saved $(date)." > "$dest/README.txt"
  echo "[$(date +%H:%M)] saved to $dest ($(grep -a 'Learning iteration' "$log" | tail -1 | grep -o '[0-9]*/[0-9]*'))"
  echo "  last iteration: $(grep -a -E 'Mean reward|Mean episode length|base_too_low|ball_speed_along_cmd_mean|touch_cadence|leg_touch' "$log" | tail -6 | tr -s ' ' | tr '\n' ';')"
  uv run python scripts/dribbling/check_dribble_touch.py "$ckpt" 2>&1 | grep -a -E "RESULT|touch steps|Traceback"
  uv run python scripts/dribbling/demo_figure8.py "$ckpt" --headless 32 2>&1 | grep -a -E "^RESULT|Traceback" | tee "$dest/figure8.txt"
  LAST_RUN=$(basename "$run_dir")
  LAST_CKPT=$(basename "$ckpt")
}

finetune 2026-11-16_07-36-48 model_19999.pt train_k1_dribble_cadence2.log policies/k1_dribble_v5_close_control "K1 dribble: k1_dribble_v4_feet_only fine-tuned with the capped touch-cadence reward (at low speed, touch the ball at least every second step)." ""
finetune "$LAST_RUN" "$LAST_CKPT" train_k1_dribble_curves.log policies/k1_dribble_v6_curves "K1 dribble: k1_dribble_v5_close_control fine-tuned with half its commands turning steadily (up to 1.2 rad/s), for curved dribbling." "MJLAB_K1_DRIBBLE_CURVES=1"
echo "[$(date +%H:%M)] done"
