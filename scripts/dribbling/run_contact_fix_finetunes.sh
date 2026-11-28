#!/usr/bin/env bash
# Fine-tune every ball policy on the corrected foot-ball contact (damping
# ratio 0.35), and the first-time pass on +-90 deg from the passer direction.
# Each is saved as a new version and measured. Meant for its own tmux session.
set -uo pipefail
cd "$(dirname "$0")/../.."

run() {  # task exp src dest log iters envs description
  local task=$1 exp=$2 src=$3 dest=$4 log=$5 iters=$6 envs=$7 what=$8
  rm -rf "logs/rsl_rl/$exp/from_contact"; mkdir -p "logs/rsl_rl/$exp/from_contact"; cp "$src" "logs/rsl_rl/$exp/from_contact/"
  echo "[$(date +%H:%M)] starting: $what (from $src)"
  tmux new-session -d -s train "cd $(pwd) && $envs uv run train $task --env.scene.num-envs 8192 --agent.resume True --agent.load-run from_contact --agent.load-checkpoint $(basename "$src") --agent.max-iterations $iters 2>&1 | tee $(pwd)/$log"
  sleep 120
  while tmux has-session -t "=train" 2>/dev/null; do sleep 60; done
  if grep -a -q Traceback "$log"; then echo "[$(date +%H:%M)] FAILED: $log"; grep -a -A12 Traceback "$log" | tail -14; LAST=""; return 1; fi
  local run_dir ckpt
  run_dir=$(ls -dt logs/rsl_rl/$exp/2*/ | head -1)
  ckpt=$(ls -t "$run_dir"model_*.pt | head -1)
  mkdir -p "$dest"; cp "$ckpt" "$dest/"; cp "$run_dir"*.onnx "$dest/" 2>/dev/null; cp -r "$run_dir"params "$dest/" 2>/dev/null; cp "$log" "$dest/train.log"
  echo "$what Corrected foot-ball contact (damping ratio 0.35), calibrated camera, torque-speed curves. From $src. Source $run_dir $(basename "$ckpt"). Saved $(date)." > "$dest/README.txt"
  echo "[$(date +%H:%M)] saved to $dest ($(grep -a 'Learning iteration' "$log" | tail -1 | grep -o '[0-9]*/[0-9]*'))"
  LAST="$dest/$(basename "$ckpt")"
}
P="MJLAB_K1_POWER_SPEED=4.5,7.0"

run Mjlab-KickPower-Flat-Booster-K1 k1_kick_power policies/k1_kick_v4_camera/model_31998.pt policies/k1_kick_v5_contact train_k1_kick_contact.log 2000 "$P" "K1 kick (ground, universal): passes 2-5 m/s within +-135 deg, shots 4.5-7 m/s within +-45 deg."
if [ -n "$LAST" ]; then
  for sp in "2.0 4.5" "4.5 7.0"; do
    uv run python scripts/dribbling/check_kick_accuracy.py "$LAST" $sp 2>&1 | grep -a -E "^Kicked|kick angle|speed ratio mean" | grep -a -v "^|"
    uv run python scripts/dribbling/check_kick_foot_speed.py "$LAST" $sp 2>&1 | grep -a "^RESULT"
  done
  env $P uv run python scripts/dribbling/check_stride_kick.py "$LAST" 2>&1 | grep -a -E "RESULT (bank|standing)"
  KICK="$LAST"
fi

run Mjlab-FirstTouchPass-Flat-Booster-K1 k1_first_touch_pass policies/k1_first_touch_pass_v1/model_24495.pt policies/k1_first_touch_pass_v2 train_k1_first_touch_pass2.log 2500 "" "K1 first-time pass: 2-4 m/s within +-90 deg of the direction the pass came from."
if [ -n "$LAST" ]; then
  uv run python scripts/dribbling/check_first_touch.py Mjlab-FirstTouchPass-Flat-Booster-K1 "$LAST" 2>&1 | grep -a "^RESULT"
  uv run python scripts/dribbling/check_touch_foot_speed.py Mjlab-FirstTouchPass-Flat-Booster-K1 "$LAST" 2>&1 | grep -a "^RESULT"
fi

run Mjlab-KickAir-Flat-Booster-K1 k1_kick_air policies/k1_kick_air_v1/model_34997.pt policies/k1_kick_air_v2 train_k1_kick_air2.log 2000 "$P" "K1 air shot (separate policy): the universal kick's speeds and directions, ball launched at 30 deg."
if [ -n "$LAST" ]; then
  for sp in "2.0 4.5" "4.5 7.0"; do
    uv run python scripts/dribbling/check_kick_loft.py "$LAST" $sp 2>&1 | grep -a "^RESULT cmd"
    uv run python scripts/dribbling/check_kick_accuracy.py "$LAST" $sp 2>&1 | grep -a -E "^Kicked|kick angle|speed ratio mean" | grep -a -v "^|"
  done
fi

run Mjlab-FirstTouch-Flat-Booster-K1 k1_first_touch policies/k1_first_touch_v1/model_20496.pt policies/k1_first_touch_v2 train_k1_first_touch2.log 3000 "" "K1 directional first touch: 0.5-1.2 m/s within +-90 deg of the direction the pass came from, tighter direction reward, staying with the ball."
if [ -n "$LAST" ]; then
  uv run python scripts/dribbling/check_first_touch.py Mjlab-FirstTouch-Flat-Booster-K1 "$LAST" 2>&1 | grep -a "^RESULT"
fi

run Mjlab-Dribble-Flat-Booster-K1 k1_dribble policies/k1_dribble_v6_curves/model_25997.pt policies/k1_dribble_v8_contact train_k1_dribble_contact.log 1500 "MJLAB_K1_DRIBBLE_CURVES=1" "K1 dribble: v6 (curves) fine-tuned on the corrected contact and calibrated camera."
if [ -n "$LAST" ]; then
  uv run python scripts/dribbling/check_dribble_touch.py "$LAST" 2>&1 | grep -a -E "RESULT|touch steps"
  uv run python scripts/dribbling/check_dribble_speed.py policies/k1_dribble_v6_curves/model_25997.pt "$LAST" 2>&1 | grep -a "^RESULT"
  uv run python scripts/dribbling/demo_figure8.py "$LAST" --headless 32 2>&1 | grep -a "^RESULT" | grep -v "not reached"
fi

run Mjlab-ReceiveWalk-Flat-Booster-K1 k1_receive_walk policies/k1_receive_walk_v2_fov40/model_16497.pt policies/k1_receive_walk_v3_contact train_k1_receive_contact.log 1500 "" "K1 receive (standing or walking), passes within +-48 deg."
if [ -n "$LAST" ]; then
  uv run python scripts/dribbling/check_receive.py "$LAST" play 2>&1 | grep -a -E "^Stayed|^Foot|^Contact|^First touch|^Pelvis"
  uv run python scripts/dribbling/check_receive_walk.py "$LAST" 2>&1 | grep -a "RESULT (walking|standing)"
fi
echo "[$(date +%H:%M)] done"
