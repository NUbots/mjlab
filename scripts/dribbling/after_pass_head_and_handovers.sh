#!/usr/bin/env bash
# Overnight 2026-11-18: head speed limit on the kick and air shot, then the
# full set of hand-over tests with the current policies.
set -uo pipefail
cd "$(dirname "$0")/../.."
echo "[$(date +%H:%M)] waiting for the pass hold-heading run (chain18)"
while tmux has-session -t "=chain18" 2>/dev/null; do sleep 60; done
P="MJLAB_K1_POWER_SPEED=4.5,7.0"
run() {  # task exp src dest log iters envs description
  local task=$1 exp=$2 src=$3 dest=$4 log=$5 iters=$6 envs=$7 what=$8
  rm -rf "logs/rsl_rl/$exp/from_head"; mkdir -p "logs/rsl_rl/$exp/from_head"; cp "$src" "logs/rsl_rl/$exp/from_head/"
  echo "[$(date +%H:%M)] starting: $what (from $src)"
  tmux new-session -d -s train "cd $(pwd) && $envs uv run train $task --env.scene.num-envs 8192 --agent.resume True --agent.load-run from_head --agent.load-checkpoint $(basename "$src") --agent.max-iterations $iters 2>&1 | tee $(pwd)/$log"
  sleep 120
  while tmux has-session -t "=train" 2>/dev/null; do sleep 60; done
  if grep -a -q Traceback "$log"; then echo "[$(date +%H:%M)] FAILED: $log"; grep -a -A12 Traceback "$log" | tail -14; LAST="$src"; return 1; fi
  local run_dir ckpt
  run_dir=$(ls -dt logs/rsl_rl/$exp/2*/ | head -1)
  ckpt=$(ls -t "$run_dir"model_*.pt | head -1)
  mkdir -p "$dest"; cp "$ckpt" "$dest/"; cp "$run_dir"*.onnx "$dest/" 2>/dev/null; cp -r "$run_dir"params "$dest/" 2>/dev/null; cp "$log" "$dest/train.log"
  echo "$what From $src. Source $run_dir $(basename "$ckpt"). Saved $(date)." > "$dest/README.txt"
  echo "[$(date +%H:%M)] saved to $dest"
  LAST="$dest/$(basename "$ckpt")"
}
run Mjlab-KickPower-Flat-Booster-K1 k1_kick_power policies/k1_kick_v6_nospin/model_35496.pt policies/k1_kick_v7_head train_k1_kick_head.log 1500 "$P" "K1 kick (ground) with a head speed limit (free below 6.5 rad/s)."
KICK="$LAST"
for sp in "2.0 4.5" "4.5 7.0"; do
  uv run python scripts/dribbling/check_head_speed.py Mjlab-KickPower-Flat-Booster-K1 "$KICK" $sp 2>&1 | grep -a "^RESULT"
  uv run python scripts/dribbling/check_kick_accuracy.py "$KICK" $sp 2>&1 | grep -a -E "^Kicked|kick angle|speed ratio mean" | grep -a -v "^|"
done
uv run python scripts/dribbling/check_turn_after.py Mjlab-KickPower-Flat-Booster-K1 "$KICK" 2>&1 | grep -a "^RESULT"
env $P uv run python scripts/dribbling/check_stride_kick.py "$KICK" 2>&1 | grep -a -E "RESULT (bank|standing)"

run Mjlab-KickAir-Flat-Booster-K1 k1_kick_air policies/k1_kick_air_v3_nospin/model_38495.pt policies/k1_kick_air_v4_head train_k1_kick_air_head.log 1500 "$P" "K1 air shot with a head speed limit (free below 6.5 rad/s)."
AIR="$LAST"
for sp in "2.0 4.5" "4.5 7.0"; do
  uv run python scripts/dribbling/check_head_speed.py Mjlab-KickAir-Flat-Booster-K1 "$AIR" $sp 2>&1 | grep -a "^RESULT"
  uv run python scripts/dribbling/check_kick_accuracy.py "$AIR" $sp 2>&1 | grep -a -E "^Kicked|kick angle|speed ratio mean" | grep -a -v "^|"
  uv run python scripts/dribbling/check_kick_loft.py "$AIR" $sp 2>&1 | grep -a "^RESULT cmd"
done
env $P uv run python scripts/dribbling/check_stride_kick.py "$AIR" 2>&1 | grep -a -E "RESULT (bank|standing)"

echo "[$(date +%H:%M)] hand-over tests"
RX=policies/k1_receive_walk_v3_contact/model_17996.pt
DR=policies/k1_dribble_v8_contact/model_27496.pt
TOUCH=policies/k1_first_touch_v2/model_23495.pt
PASS=$(ls -t policies/k1_first_touch_pass_v4_hold/model_*.pt 2>/dev/null | head -1)
[ -z "$PASS" ] && PASS=policies/k1_first_touch_pass_v3/model_28493.pt
echo "== receive -> dribble"
uv run python scripts/dribbling/check_receive_to_dribble.py "$RX" "$DR" 2>&1 | grep -a -E "^Before|^After|^  fell|^  ball"
echo "== first touch -> dribble"
uv run python scripts/dribbling/check_handover_touch_dribble.py "$TOUCH" "$DR" 2>&1 | grep -a "^RESULT"
echo "== walk -> receive"
uv run python scripts/dribbling/demo_walk_receive.py "$RX" --headless 30 2>&1 | grep -a "^RESULT"
echo "== walk -> first touch"
uv run python scripts/dribbling/check_handover_walk_skill.py Mjlab-FirstTouch-Flat-Booster-K1 "$TOUCH" 0.5 1.2 2>&1 | grep -a "^RESULT"
echo "== walk -> first-time pass"
uv run python scripts/dribbling/check_handover_walk_skill.py Mjlab-FirstTouchPass-Flat-Booster-K1 "$PASS" 2.0 4.0 2>&1 | grep -a "^RESULT"
echo "== receive -> dribble -> shoot (ground kick)"
uv run python scripts/dribbling/demo_receive_dribble_shoot.py "$RX" "$DR" "$KICK" --headless 40 2>&1 | grep -a "^RESULT"
echo "== receive -> dribble -> shoot (air shot)"
uv run python scripts/dribbling/demo_receive_dribble_shoot.py "$RX" "$DR" "$AIR" --headless 40 2>&1 | grep -a "^RESULT"
echo "[$(date +%H:%M)] done"
