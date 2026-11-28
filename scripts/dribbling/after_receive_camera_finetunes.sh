#!/usr/bin/env bash
# After the receive fine-tune: short fine-tunes of the dribble and the kick
# with the calibrated camera field of view (106.2 x 95.0 deg), each saved and
# measured. The dribble also trains on fast straight commands. Meant to run in its own tmux session.
set -uo pipefail
cd "$(dirname "$0")/../.."
echo "[$(date +%H:%M)] waiting for the receive fine-tune (chain12) to finish"
while tmux has-session -t "=chain12" 2>/dev/null; do sleep 60; done

stage() {  # task experiment src_ckpt dest log env description iterations
  local task=$1 exp=$2 src=$3 dest=$4 log=$5 envs=$6 what=$7 iters=${8:-1500}
  rm -rf "logs/rsl_rl/$exp/from_camera"; mkdir -p "logs/rsl_rl/$exp/from_camera"; cp "$src" "logs/rsl_rl/$exp/from_camera/"
  echo "[$(date +%H:%M)] starting: $what"
  tmux new-session -d -s train "cd $(pwd) && $envs uv run train $task --env.scene.num-envs 8192 --agent.resume True --agent.load-run from_camera --agent.load-checkpoint $(basename "$src") --agent.max-iterations $iters 2>&1 | tee $(pwd)/$log"
  sleep 120
  while tmux has-session -t "=train" 2>/dev/null; do sleep 60; done
  local run_dir ckpt
  run_dir=$(ls -dt logs/rsl_rl/$exp/2*/ | head -1)
  ckpt=$(ls -t "$run_dir"model_*.pt | head -1)
  mkdir -p "$dest"; cp "$ckpt" "$dest/"; cp "$run_dir"*.onnx "$dest/" 2>/dev/null; cp -r "$run_dir"params "$dest/" 2>/dev/null; cp "$log" "$dest/train.log"
  echo "$what Calibrated camera field of view 106.2 x 95.0 deg. Source $run_dir $(basename "$ckpt"). Saved $(date)." > "$dest/README.txt"
  echo "[$(date +%H:%M)] saved to $dest ($(grep -a 'Learning iteration' "$log" | tail -1 | grep -o '[0-9]*/[0-9]*'))"
  echo "  last iteration: $(grep -a -E 'Mean reward|Mean episode length|ball_visible|struck|ball_speed_along_cmd_mean' "$log" | tail -5 | tr -s ' ' | tr '\n' ';')"
  LAST="$dest/$(basename "$ckpt")"
}

stage Mjlab-Dribble-Flat-Booster-K1 k1_dribble policies/k1_dribble_v6_curves/model_25997.pt policies/k1_dribble_v7_camera train_k1_dribble_camera.log "MJLAB_K1_DRIBBLE_CURVES=1 MJLAB_K1_DRIBBLE_SPRINT=1" "K1 dribble: k1_dribble_v6_curves fine-tuned with the calibrated camera and fast straight commands (30% of commands 1.2-1.8 m/s within 29 deg of the heading; curved commands and touch cadence kept)." 2500
uv run python scripts/dribbling/check_dribble_touch.py "$LAST" 2>&1 | grep -a -E "RESULT|touch steps"
uv run python scripts/dribbling/check_dribble_speed.py policies/k1_dribble_v6_curves/model_25997.pt "$LAST" 2>&1 | grep -a "^RESULT"
uv run python scripts/dribbling/demo_figure8.py "$LAST" --headless 32 2>&1 | grep -a "^RESULT" | tee policies/k1_dribble_v7_camera/figure8.txt

kick=$(ls -t policies/k1_kick_power_v3_no_pinch/model_*.pt 2>/dev/null | head -1)
[ -z "$kick" ] && kick=$(ls -t policies/k1_kick_latest_backup/model_*.pt | head -1)
stage Mjlab-KickPower-Flat-Booster-K1 k1_kick_power "$kick" policies/k1_kick_v4_camera train_k1_kick_camera.log "MJLAB_K1_POWER_SPEED=5.0,8.0" "K1 kick: $(dirname "$kick" | xargs basename) fine-tuned with the calibrated camera (power 5-8 m/s, ground-keeping, squeeze penalty kept)."
for sp in "2.0 5.0" "5.0 8.0"; do
  uv run python scripts/dribbling/check_kick_accuracy.py "$LAST" $sp 2>&1 | grep -a -E "^Kicked|kick angle|speed ratio mean|camera" | grep -a -v "^|"
  uv run python scripts/dribbling/check_kick_pinch.py "$LAST" $sp 2>&1 | grep -a "^RESULT"
done
MJLAB_K1_POWER_SPEED=5.0,8.0 uv run python scripts/dribbling/check_stride_kick.py "$LAST" 2>&1 | grep -a -E "RESULT (bank|standing)"
echo "[$(date +%H:%M)] done"
