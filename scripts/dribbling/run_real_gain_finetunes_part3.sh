#!/usr/bin/env bash
# Fine-tune every ball skill onto the real-robot PD gains (legs kp 80 / kd 4,
# ankles 50 / 2, arms 10 / 1, head 4 / 0.25), ramping the gains up from the old
# set over the first 1,000 iterations. Receive, directional first touch and
# first-time pass also move to passes up to 8 m. The dribble goes first, then
# its state bank is re-recorded for the kick and air shot. Each policy is saved
# as a new version and measured. Meant for its own tmux session.
set -uo pipefail
cd "$(dirname "$0")/../.."
# Part 3 (2026-11-20, until about 18:00): after part 2, more training for what
# regressed, and training on the hand-overs between skills. The receive (v4)
# fell in about half of its training episodes once 8 m passes and full gains
# were both on; the tight-turn dribble (v10) lost speed at fast commands. The
# dribble then trains from the states where the receive and the first touch
# hand over to it, and the kicks from dribble, receive and first-touch states.
while tmux has-session -t "=queue2" 2>/dev/null; do sleep 60; done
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
B=policies/state_banks
newest() { ls -t $1/model_*.pt 2>/dev/null | head -1; }
TOUCH=$(newest policies/k1_first_touch_v4_real_gains_long); TOUCH=${TOUCH:-policies/k1_first_touch_v2/model_23495.pt}
PASS=$(newest policies/k1_first_touch_pass_v5_real_gains_long); PASS=${PASS:-policies/k1_first_touch_pass_v4_hold/model_29992.pt}
RECEIVE=policies/k1_receive_walk_v4_real_gains_long/model_21495.pt
DRIBBLE=policies/k1_dribble_v10_tight_turns/model_32994.pt
KICK=policies/k1_kick_v9_real_gains/model_39494.pt
AIR=policies/k1_kick_air_v5_real_gains/model_42493.pt
handovers() {
  echo "[$(date +%H:%M)] hand-over tests: receive $RECEIVE, touch $TOUCH, pass $PASS, dribble $DRIBBLE"
  uv run python scripts/dribbling/check_handover_walk_skill.py Mjlab-FirstTouch-Flat-Booster-K1 "$TOUCH" 0.5 1.2 2>&1 | grep -a "^RESULT"
  uv run python scripts/dribbling/check_handover_walk_skill.py Mjlab-FirstTouchPass-Flat-Booster-K1 "$PASS" 2.0 4.0 2>&1 | grep -a "^RESULT"
  uv run python scripts/dribbling/check_handover_touch_dribble.py "$TOUCH" "$DRIBBLE" 2>&1 | grep -a "^RESULT"
  uv run python scripts/dribbling/check_receive_to_dribble.py "$RECEIVE" "$DRIBBLE" 2>&1 | grep -a "^RESULT"
}

# 1. Receive: more iterations on passes up to 8 m.
MJLAB_K1_GAIN_RAMP_ITERS=0 run Mjlab-ReceiveWalk-Flat-Booster-K1 k1_receive_walk "$RECEIVE" policies/k1_receive_walk_v5_long_more train_k1_receive_more.log 2500 "" "K1 receive, 2,500 more iterations on passes up to 8 m."
if [ -n "$LAST" ]; then
  RECEIVE="$LAST"
  swap Mjlab-ReceiveWalk-Flat-Booster-K1 "$LAST"
  LONG_PASS=1 swap Mjlab-ReceiveWalk-Flat-Booster-K1 "$LAST"
  uv run python scripts/dribbling/check_receive_walk.py "$LAST" 2>&1 | grep -a -E "RESULT (walking|standing)"
fi

# 2. Hand-over states out of the receive and the first touch.
echo "[$(date +%H:%M)] recording hand-over states from $RECEIVE and $TOUCH"
uv run python scripts/dribbling/collect_handover_bank.py Mjlab-ReceiveWalk-Flat-Booster-K1 "$RECEIVE" $B/k1_receive_handover_bank.pt 2>&1 | grep -a -E "^Saved|Traceback"
uv run python scripts/dribbling/collect_handover_bank.py Mjlab-FirstTouch-Flat-Booster-K1 "$TOUCH" $B/k1_first_touch_handover_bank.pt 2>&1 | grep -a -E "^Saved|Traceback"
uv run python scripts/dribbling/merge_state_banks.py $B/k1_dribble_handover_bank.pt $B/k1_receive_handover_bank.pt:0.5 $B/k1_first_touch_handover_bank.pt:0.5 2>&1 | tail -1

# 3. Dribble: tight turns kept, sprints back on, half the episodes from hand-overs.
MJLAB_K1_GAIN_RAMP_ITERS=0 run Mjlab-Dribble-Flat-Booster-K1 k1_dribble "$DRIBBLE" policies/k1_dribble_v11_handover train_k1_dribble_handover.log 2000 "MJLAB_K1_DRIBBLE_CURVES=1 MJLAB_K1_DRIBBLE_TIGHT=1 MJLAB_K1_DRIBBLE_SPRINT=1 MJLAB_K1_DRIBBLE_BANK=$B/k1_dribble_handover_bank.pt" "K1 dribble: tight turns, sprints (1.2-1.8 m/s), half the episodes starting from receive and first-touch hand-overs."
if [ -n "$LAST" ]; then
  DRIBBLE="$LAST"
  uv run python scripts/dribbling/check_dribble_speed.py "$LAST" 2>&1 | grep -a "^RESULT"
  uv run python scripts/dribbling/demo_figure8.py "$LAST" --headless 32 2>&1 | grep -a "^RESULT" | grep -v "not reached"
  cp $B/k1_dribble_bank.pt $B/k1_dribble_bank_from_v10.pt
  echo "[$(date +%H:%M)] recording the dribble state bank from $LAST"
  env $C uv run python scripts/dribbling/collect_state_bank.py "$LAST" 2>&1 | grep -a -i -E "saved|Traceback" | tail -2
fi
uv run python scripts/dribbling/merge_state_banks.py $B/k1_kick_handover_bank.pt $B/k1_dribble_bank.pt:0.6 $B/k1_receive_handover_bank.pt:0.25 $B/k1_first_touch_handover_bank.pt:0.15 2>&1 | tail -1

# 4. Kick and air shot: from dribble, receive and first-touch states.
MJLAB_K1_GAIN_RAMP_ITERS=0 run Mjlab-KickPower-Flat-Booster-K1 k1_kick_power "$KICK" policies/k1_kick_v10_handover train_k1_kick_handover.log 1200 "$P MJLAB_K1_KICK_BANK=$B/k1_kick_handover_bank.pt" "K1 kick (ground) from dribble (60%), receive (25%) and first-touch (15%) states."
if [ -n "$LAST" ]; then
  KICK="$LAST"
  for sp in "2.0 4.5" "4.5 7.0"; do
    uv run python scripts/dribbling/check_kick_accuracy.py "$LAST" $sp 2>&1 | grep -a -E "^Kicked|kick angle|speed ratio mean" | grep -a -v "^|"
  done
  env $P uv run python scripts/dribbling/check_stride_kick.py "$LAST" 2>&1 | grep -a -E "RESULT (bank|standing)"
  env $P uv run python scripts/dribbling/check_head_speed.py Mjlab-KickPower-Flat-Booster-K1 "$LAST" 2.0 4.5 2>&1 | grep -a "^RESULT"
fi
MJLAB_K1_GAIN_RAMP_ITERS=0 run Mjlab-KickAir-Flat-Booster-K1 k1_kick_air "$AIR" policies/k1_kick_air_v6_handover train_k1_kick_air_handover.log 1200 "$P MJLAB_K1_KICK_BANK=$B/k1_kick_handover_bank.pt" "K1 air shot from dribble (60%), receive (25%) and first-touch (15%) states."
if [ -n "$LAST" ]; then
  AIR="$LAST"
  for sp in "2.0 4.5" "4.5 7.0"; do
    uv run python scripts/dribbling/check_kick_loft.py "$LAST" $sp 2>&1 | grep -a "^RESULT cmd"
    uv run python scripts/dribbling/check_kick_accuracy.py "$LAST" $sp 2>&1 | grep -a -E "^Kicked|kick angle|speed ratio mean" | grep -a -v "^|"
  done
fi

# 5. First touch and first-time pass: more iterations on long passes.
MJLAB_K1_GAIN_RAMP_ITERS=0 run Mjlab-FirstTouch-Flat-Booster-K1 k1_first_touch "$TOUCH" policies/k1_first_touch_v5_long_more train_k1_first_touch_more.log 1000 "" "K1 directional first touch, 1,000 more iterations on passes up to 8 m."
if [ -n "$LAST" ]; then
  TOUCH="$LAST"
  uv run python scripts/dribbling/check_first_touch.py Mjlab-FirstTouch-Flat-Booster-K1 "$LAST" 2>&1 | grep -a "^RESULT"
  LONG_PASS=1 swap Mjlab-FirstTouch-Flat-Booster-K1 "$LAST"
fi
MJLAB_K1_GAIN_RAMP_ITERS=0 run Mjlab-FirstTouchPass-Flat-Booster-K1 k1_first_touch_pass "$PASS" policies/k1_first_touch_pass_v6_long_more train_k1_first_touch_pass_more.log 1000 "" "K1 first-time pass, 1,000 more iterations on passes up to 8 m."
if [ -n "$LAST" ]; then
  PASS="$LAST"
  uv run python scripts/dribbling/check_first_touch.py Mjlab-FirstTouchPass-Flat-Booster-K1 "$LAST" 2>&1 | grep -a "^RESULT"
  LONG_PASS=1 swap Mjlab-FirstTouchPass-Flat-Booster-K1 "$LAST"
fi

handovers
echo "[$(date +%H:%M)] part 3 done"
