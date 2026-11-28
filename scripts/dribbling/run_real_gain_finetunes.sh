#!/usr/bin/env bash
# Fine-tune every ball skill onto the real-robot PD gains (legs kp 80 / kd 4,
# ankles 50 / 2, arms 10 / 1, head 4 / 0.25), ramping the gains up from the old
# set over the first 1,000 iterations. Receive, directional first touch and
# first-time pass also move to passes up to 8 m. The dribble goes first, then
# its state bank is re-recorded for the kick and air shot. Each policy is saved
# as a new version and measured. Meant for its own tmux session.
set -uo pipefail
cd "$(dirname "$0")/../.."
export MJLAB_K1_GAIN_RAMP_ITERS=1000

run() {  # task exp src dest log iters envs description
  local task=$1 exp=$2 src=$3 dest=$4 log=$5 iters=$6 envs=$7 what=$8
  rm -rf "logs/rsl_rl/$exp/from_gains"; mkdir -p "logs/rsl_rl/$exp/from_gains"; cp "$src" "logs/rsl_rl/$exp/from_gains/"
  echo "[$(date +%H:%M)] starting: $what (from $src, $iters iterations)"
  tmux new-session -d -s train "cd $(pwd) && MJLAB_K1_GAIN_RAMP_ITERS=$MJLAB_K1_GAIN_RAMP_ITERS $envs uv run train $task --env.scene.num-envs 8192 --agent.resume True --agent.load-run from_gains --agent.load-checkpoint $(basename "$src") --agent.max-iterations $iters 2>&1 | tee $(pwd)/$log"
  sleep 120
  while tmux has-session -t "=train" 2>/dev/null; do sleep 60; done
  if grep -a -q Traceback "$log"; then echo "[$(date +%H:%M)] FAILED: $log"; grep -a -A12 Traceback "$log" | tail -14; LAST=""; return 1; fi
  local run_dir ckpt
  run_dir=$(ls -dt logs/rsl_rl/$exp/2*/ | head -1)
  ckpt=$(ls -t "$run_dir"model_*.pt | head -1)
  mkdir -p "$dest"; cp "$ckpt" "$dest/"; cp "$run_dir"*.onnx "$dest/" 2>/dev/null; cp -r "$run_dir"params "$dest/" 2>/dev/null; cp "$log" "$dest/train.log"
  echo "$what Real-robot PD gains (legs 80/4, ankles 50/2, arms 10/1, head 4/0.25), ramped from the old gains over 1,000 iterations. From $src. Source $run_dir $(basename "$ckpt"). Saved $(date)." > "$dest/README.txt"
  echo "[$(date +%H:%M)] saved to $dest ($(grep -a 'Learning iteration' "$log" | tail -1 | grep -o '[0-9]*/[0-9]*'))"
  LAST="$dest/$(basename "$ckpt")"
}
swap() { MJLAB_K1_GAIN_RAMP_ITERS=0 uv run python scripts/dribbling/check_gain_swap.py "$@" 2>&1 | grep -a "^RESULT"; }
P="MJLAB_K1_POWER_SPEED=4.5,7.0"
C="MJLAB_K1_DRIBBLE_CURVES=1"

run Mjlab-Dribble-Flat-Booster-K1 k1_dribble policies/k1_dribble_v8_contact/model_27496.pt policies/k1_dribble_v9_real_gains train_k1_dribble_gains.log 2500 "$C" "K1 dribble."
if [ -n "$LAST" ]; then
  DRIBBLE="$LAST"
  swap Mjlab-Dribble-Flat-Booster-K1 "$LAST"
  uv run python scripts/dribbling/check_dribble_speed.py "$LAST" 2>&1 | grep -a "^RESULT"
  uv run python scripts/dribbling/demo_figure8.py "$LAST" --headless 32 2>&1 | grep -a "^RESULT" | grep -v "not reached"
  echo "[$(date +%H:%M)] recording the dribble state bank from $LAST"
  env $C uv run python scripts/dribbling/collect_state_bank.py "$LAST" 2>&1 | grep -a -i -E "saved|states|Traceback" | tail -3
fi

run Mjlab-KickPower-Flat-Booster-K1 k1_kick_power policies/k1_kick_v7_head/model_36995.pt policies/k1_kick_v9_real_gains train_k1_kick_gains.log 2500 "$P" "K1 kick (ground): passes 2-4.5 m/s within +-135 deg, shots 4.5-7 m/s within +-45 deg."
if [ -n "$LAST" ]; then
  for sp in "2.0 4.5" "4.5 7.0"; do
    uv run python scripts/dribbling/check_kick_accuracy.py "$LAST" $sp 2>&1 | grep -a -E "^Kicked|kick angle|speed ratio mean" | grep -a -v "^|"
    uv run python scripts/dribbling/check_kick_foot_speed.py "$LAST" $sp 2>&1 | grep -a "^RESULT"
  done
  env $P uv run python scripts/dribbling/check_stride_kick.py "$LAST" 2>&1 | grep -a -E "RESULT (bank|standing)"
  for sp in "2.0 4.5" "4.5 7.0"; do
    env $P uv run python scripts/dribbling/check_head_speed.py Mjlab-KickPower-Flat-Booster-K1 "$LAST" $sp 2>&1 | grep -a "^RESULT"
  done
fi

run Mjlab-KickAir-Flat-Booster-K1 k1_kick_air policies/k1_kick_air_v4_head/model_39994.pt policies/k1_kick_air_v5_real_gains train_k1_kick_air_gains.log 2500 "$P" "K1 air shot: the kick's speeds and directions, ball launched at 30 deg."
if [ -n "$LAST" ]; then
  for sp in "2.0 4.5" "4.5 7.0"; do
    uv run python scripts/dribbling/check_kick_loft.py "$LAST" $sp 2>&1 | grep -a "^RESULT cmd"
    uv run python scripts/dribbling/check_kick_accuracy.py "$LAST" $sp 2>&1 | grep -a -E "^Kicked|kick angle|speed ratio mean" | grep -a -v "^|"
  done
fi

run Mjlab-ReceiveWalk-Flat-Booster-K1 k1_receive_walk policies/k1_receive_walk_v3_contact/model_17996.pt policies/k1_receive_walk_v4_real_gains_long train_k1_receive_gains.log 3500 "" "K1 receive (standing or walking), passes up to 8 m within +-48 deg."
if [ -n "$LAST" ]; then
  RECEIVE="$LAST"
  swap Mjlab-ReceiveWalk-Flat-Booster-K1 "$LAST"
  LONG_PASS=1 swap Mjlab-ReceiveWalk-Flat-Booster-K1 "$LAST"
  uv run python scripts/dribbling/check_receive_walk.py "$LAST" 2>&1 | grep -a -E "RESULT (walking|standing)"
fi

run Mjlab-FirstTouchPass-Flat-Booster-K1 k1_first_touch_pass policies/k1_first_touch_pass_v4_hold/model_29992.pt policies/k1_first_touch_pass_v5_real_gains_long train_k1_first_touch_pass_gains.log 3500 "" "K1 first-time pass: 2-4 m/s within +-90 deg of the direction the pass came from, passes up to 8 m."
if [ -n "$LAST" ]; then
  PASS="$LAST"
  uv run python scripts/dribbling/check_first_touch.py Mjlab-FirstTouchPass-Flat-Booster-K1 "$LAST" 2>&1 | grep -a "^RESULT"
  LONG_PASS=1 swap Mjlab-FirstTouchPass-Flat-Booster-K1 "$LAST"
  uv run python scripts/dribbling/check_touch_foot_speed.py Mjlab-FirstTouchPass-Flat-Booster-K1 "$LAST" 2>&1 | grep -a "^RESULT"
fi

run Mjlab-FirstTouch-Flat-Booster-K1 k1_first_touch policies/k1_first_touch_v2/model_23495.pt policies/k1_first_touch_v4_real_gains_long train_k1_first_touch_gains.log 3500 "" "K1 directional first touch: 0.5-1.2 m/s within +-90 deg of the direction the pass came from, passes up to 8 m."
if [ -n "$LAST" ]; then
  TOUCH="$LAST"
  uv run python scripts/dribbling/check_first_touch.py Mjlab-FirstTouch-Flat-Booster-K1 "$LAST" 2>&1 | grep -a "^RESULT"
  LONG_PASS=1 swap Mjlab-FirstTouch-Flat-Booster-K1 "$LAST"
fi

echo "[$(date +%H:%M)] hand-over tests (old walk: its gains now match the ball skills')"
[ -n "${TOUCH:-}" ] && uv run python scripts/dribbling/check_handover_walk_skill.py Mjlab-FirstTouch-Flat-Booster-K1 "$TOUCH" 0.5 1.2 2>&1 | grep -a "^RESULT"
[ -n "${PASS:-}" ] && uv run python scripts/dribbling/check_handover_walk_skill.py Mjlab-FirstTouchPass-Flat-Booster-K1 "$PASS" 2.0 4.0 2>&1 | grep -a "^RESULT"
[ -n "${TOUCH:-}" ] && [ -n "${DRIBBLE:-}" ] && uv run python scripts/dribbling/check_handover_touch_dribble.py "$TOUCH" "$DRIBBLE" 2>&1 | grep -a "^RESULT"
[ -n "${RECEIVE:-}" ] && [ -n "${DRIBBLE:-}" ] && uv run python scripts/dribbling/check_receive_to_dribble.py "$RECEIVE" "$DRIBBLE" 2>&1 | grep -a "^RESULT"
echo "[$(date +%H:%M)] done"
