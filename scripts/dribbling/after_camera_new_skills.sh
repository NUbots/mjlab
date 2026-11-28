#!/usr/bin/env bash
# After the camera fine-tunes: three new policies, each saved separately.
#   1. Air shot, from the camera kick.
#   2. Directional first touch, from the receive policy.
#   3. First-time pass, from the directional first touch.
set -uo pipefail
cd "$(dirname "$0")/../.."
echo "[$(date +%H:%M)] waiting for the camera fine-tunes (chain13) to finish"
while tmux has-session -t "=chain13" 2>/dev/null; do sleep 60; done

run() {  # task exp src dest log iters envs description
  local task=$1 exp=$2 src=$3 dest=$4 log=$5 iters=$6 envs=$7 what=$8
  rm -rf "logs/rsl_rl/$exp/from_start"; mkdir -p "logs/rsl_rl/$exp/from_start"; cp "$src" "logs/rsl_rl/$exp/from_start/"
  echo "[$(date +%H:%M)] starting: $what (from $src)"
  tmux new-session -d -s train "cd $(pwd) && $envs uv run train $task --env.scene.num-envs 8192 --agent.resume True --agent.load-run from_start --agent.load-checkpoint $(basename "$src") --agent.max-iterations $iters 2>&1 | tee $(pwd)/$log"
  sleep 120
  while tmux has-session -t "=train" 2>/dev/null; do sleep 60; done
  local run_dir ckpt
  run_dir=$(ls -dt logs/rsl_rl/$exp/2*/ | head -1)
  ckpt=$(ls -t "$run_dir"model_*.pt | head -1)
  mkdir -p "$dest"; cp "$ckpt" "$dest/"; cp "$run_dir"*.onnx "$dest/" 2>/dev/null; cp -r "$run_dir"params "$dest/" 2>/dev/null; cp "$log" "$dest/train.log"
  echo "$what Started from $src. Source $run_dir $(basename "$ckpt"). Saved $(date)." > "$dest/README.txt"
  echo "[$(date +%H:%M)] saved to $dest ($(grep -a 'Learning iteration' "$log" | tail -1 | grep -o '[0-9]*/[0-9]*'))"
  LAST="$dest/$(basename "$ckpt")"
}

kick=$(ls -t policies/k1_kick_v4_camera/model_*.pt 2>/dev/null | head -1)
[ -z "$kick" ] && kick=$(ls -t policies/k1_kick_power_v3_no_pinch/model_*.pt | head -1)
run Mjlab-KickAir-Flat-Booster-K1 k1_kick_air "$kick" policies/k1_kick_air_v1 train_k1_kick_air.log 3000 "MJLAB_K1_POWER_SPEED=5.0,8.0" "K1 air shot (separate policy): the universal kick's speeds and directions, ball launched at 30 deg."
uv run python scripts/dribbling/check_kick_loft.py "$LAST" 3.0 5.0 2>&1 | grep -a "^RESULT cmd"
uv run python scripts/dribbling/check_kick_loft.py "$LAST" 5.0 8.0 2>&1 | grep -a "^RESULT cmd"
for sp in "2.0 5.0" "5.0 8.0"; do uv run python scripts/dribbling/check_kick_accuracy.py "$LAST" $sp 2>&1 | grep -a -E "^Kicked|kick angle|speed ratio mean" | grep -a -v "^|"; done

rx=$(ls -t policies/k1_receive_walk_v2_fov40/model_*.pt 2>/dev/null | head -1)
[ -z "$rx" ] && rx=$(ls -t policies/k1_receive_walk_v1/model_*.pt | head -1)
run Mjlab-FirstTouch-Flat-Booster-K1 k1_first_touch "$rx" policies/k1_first_touch_v1 train_k1_first_touch.log 4000 "" "K1 directional first touch: receive a pass and take it away at 0.5-1.2 m/s, up to 90 deg either side, staying with it for the dribble to take over."
uv run python scripts/dribbling/check_first_touch.py Mjlab-FirstTouch-Flat-Booster-K1 "$LAST" 2>&1 | grep -a "^RESULT"
touch="$LAST"

run Mjlab-FirstTouchPass-Flat-Booster-K1 k1_first_touch_pass "$touch" policies/k1_first_touch_pass_v1 train_k1_first_touch_pass.log 4000 "" "K1 first-time pass: receive and pass on in one touch at 2-4 m/s, within 45 deg either side of the heading."
uv run python scripts/dribbling/check_first_touch.py Mjlab-FirstTouchPass-Flat-Booster-K1 "$LAST" 2>&1 | grep -a "^RESULT"
echo "[$(date +%H:%M)] done"
