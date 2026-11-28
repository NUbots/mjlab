#!/usr/bin/env bash
# Part 4 (2026-11-20 12:45, until about 18:30). Fine-tunes on the real-robot gains
# with the entropy bonus cut from 0.01 to 0.002: with 0.01 the action noise grew
# whenever a task got harder (receive std 0.36 -> 0.53, first touch likewise)
# until the policy fell over. Receive and first touch keep their best checkpoint
# by test rather than the last one. Adds hand-over training: the dribble starts
# half its episodes from receive and first-touch hand-overs; the kicks start
# from dribble (60%), receive (25%) and first-touch (15%) states.
set -uo pipefail
cd "$(dirname "$0")/../.."
EXTRA="--agent.algorithm.entropy-coef 0.002"
export MJLAB_K1_GAIN_RAMP_ITERS=0
run() {  # task exp src dest log iters envs description
  local task=$1 exp=$2 src=$3 dest=$4 log=$5 iters=$6 envs=$7 what=$8
  rm -rf "logs/rsl_rl/$exp/from_gains"; mkdir -p "logs/rsl_rl/$exp/from_gains"; cp "$src" "logs/rsl_rl/$exp/from_gains/"
  echo "[$(date +%H:%M)] starting: $what (from $src, $iters iterations)"
  tmux new-session -d -s train "cd $(pwd) && MJLAB_K1_GAIN_RAMP_ITERS=$MJLAB_K1_GAIN_RAMP_ITERS $envs uv run train $task --env.scene.num-envs 8192 --agent.resume True --agent.load-run from_gains --agent.load-checkpoint $(basename "$src") --agent.max-iterations $iters $EXTRA 2>&1 | tee $(pwd)/$log"
  sleep 120
  while tmux has-session -t "=train" 2>/dev/null; do sleep 60; done
  if grep -a -q Traceback "$log"; then echo "[$(date +%H:%M)] FAILED: $log"; grep -a -A12 Traceback "$log" | tail -14; LAST=""; return 1; fi
  local run_dir ckpt
  run_dir=$(ls -dt logs/rsl_rl/$exp/2*/ | head -1)
  ckpt=$(ls -t "$run_dir"model_*.pt | head -1)
  mkdir -p "$dest"; cp "$ckpt" "$dest/"; cp "$run_dir"*.onnx "$dest/" 2>/dev/null; cp -r "$run_dir"params "$dest/" 2>/dev/null; cp "$log" "$dest/train.log"
  echo "$what Real-robot PD gains (legs 80/4, ankles 50/2, arms 10/1, head 4/0.25), entropy coefficient 0.002. From $src. Source $run_dir $(basename "$ckpt"). Saved $(date)." > "$dest/README.txt"
  echo "[$(date +%H:%M)] saved to $dest ($(grep -a 'Learning iteration' "$log" | tail -1 | grep -o '[0-9]*/[0-9]*'))"
  LAST="$dest/$(basename "$ckpt")"
}
swap() { MJLAB_K1_GAIN_RAMP_ITERS=0 uv run python scripts/dribbling/check_gain_swap.py "$@" 2>&1 | grep -a "^RESULT"; }
P="MJLAB_K1_POWER_SPEED=4.5,7.0"
C="MJLAB_K1_DRIBBLE_CURVES=1"
B=policies/state_banks
TOUCH=policies/k1_first_touch_v4_real_gains_long/model_25500.pt
PASS=policies/k1_first_touch_pass_v5_real_gains_long/model_33491.pt
RECEIVE=policies/k1_receive_walk_v4_real_gains_long/model_19000.pt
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
heading() {  # task ckpt -> "heading_error touched" on 1.8-4 m passes
  PASS_RANGE=1.8,4.0 MJLAB_K1_GAIN_RAMP_ITERS=0 uv run python scripts/dribbling/check_gain_swap.py "$1" "$2" 2>&1 | grep -a "^RESULT" | tail -1 | sed -E 's/.*redirect_heading_error_deg=([0-9.]+).*touched=([0-9.]+).*/\1 \2/'
}
best_of_run() {  # task exp start_ckpt -> sets BEST to the checkpoint with the lowest heading error (touched >= 0.85)
  local task=$1 exp=$2 best=$3 err ck
  local run_dir; run_dir=$(ls -dt logs/rsl_rl/$exp/2*/ | head -1)
  read -r err _ <<< "$(heading "$task" "$best")"
  echo "  start $best: heading error $err"
  for ck in "$run_dir"model_*.pt; do
    read -r e t <<< "$(heading "$task" "$ck")"
    echo "  $ck: heading error $e, touched $t"
    if awk -v e="$e" -v b="$err" -v t="$t" 'BEGIN{exit !(e < b && t >= 0.85)}'; then best=$ck; err=$e; fi
  done
  BEST=$best
  echo "  best: $BEST ($err deg)"
}
rx_score() {  # ckpt -> score: trapped (normal + 5-8 m passes) - 2 x falls (both)
  local a b
  a=$(MJLAB_K1_GAIN_RAMP_ITERS=0 uv run python scripts/dribbling/check_gain_swap.py Mjlab-ReceiveWalk-Flat-Booster-K1 "$1" 2>&1 | grep -a "^RESULT" | tail -1)
  b=$(LONG_PASS=1 MJLAB_K1_GAIN_RAMP_ITERS=0 uv run python scripts/dribbling/check_gain_swap.py Mjlab-ReceiveWalk-Flat-Booster-K1 "$1" 2>&1 | grep -a "^RESULT" | tail -1)
  echo "  $1: normal: $(echo "$a" | grep -o -E 'fell=[0-9]+%|trapped=[0-9.]+' | tr '\n' ' ') long: $(echo "$b" | grep -o -E 'fell=[0-9]+%|trapped=[0-9.]+' | tr '\n' ' ')" >&2
  awk -v a="$a" -v b="$b" 'function g(s,k,  m){ if (match(s, k "=[0-9.]+")) { m=substr(s,RSTART+length(k)+1,RLENGTH-length(k)-1); return m+0 } return -9 }
    BEGIN{ printf "%.4f\n", g(a,"trapped") + g(b,"trapped") - 0.02*(g(a,"fell") + g(b,"fell")) }'
}

# 1. Receive v5 from v4's model_19000, best checkpoint by test.
run Mjlab-ReceiveWalk-Flat-Booster-K1 k1_receive_walk "$RECEIVE" policies/k1_receive_walk_v5_stable train_k1_receive_stable.log 1200 "" "K1 receive, 1,200 more iterations on passes up to 8 m, from v4's model_19000."
if [ -n "$LAST" ]; then
  echo "[$(date +%H:%M)] picking the receive checkpoint"
  best=$RECEIVE; bs=$(rx_score "$RECEIVE")
  for ck in $(ls -dt logs/rsl_rl/k1_receive_walk/2*/ | head -1)model_*.pt; do
    s=$(rx_score "$ck"); if awk -v s="$s" -v b="$bs" 'BEGIN{exit !(s > b)}'; then best=$ck; bs=$s; fi
  done
  echo "  best: $best (score $bs)"
  if [ "$best" != "$RECEIVE" ]; then cp "$best" policies/k1_receive_walk_v5_stable/; RECEIVE="policies/k1_receive_walk_v5_stable/$(basename "$best")"; echo "Best by test: $(basename "$best")" >> policies/k1_receive_walk_v5_stable/README.txt; fi
  echo "  using $RECEIVE"
  uv run python scripts/dribbling/check_receive_walk.py "$RECEIVE" 2>&1 | grep -a -E "RESULT (walking|standing)"
fi

# 2. Hand-over states out of the receive and the first touch.
echo "[$(date +%H:%M)] recording hand-over states from $RECEIVE and $TOUCH"
uv run python scripts/dribbling/collect_handover_bank.py Mjlab-ReceiveWalk-Flat-Booster-K1 "$RECEIVE" $B/k1_receive_handover_bank.pt 2>&1 | grep -a -E "^Saved|Traceback"
uv run python scripts/dribbling/merge_state_banks.py $B/k1_dribble_handover_bank.pt $B/k1_receive_handover_bank.pt:0.5 $B/k1_first_touch_handover_bank.pt:0.5 2>&1 | tail -1

# 3. Dribble: tight turns kept, sprints back on, half the episodes from hand-overs.
run Mjlab-Dribble-Flat-Booster-K1 k1_dribble "$DRIBBLE" policies/k1_dribble_v11_handover train_k1_dribble_handover.log 1500 "MJLAB_K1_DRIBBLE_CURVES=1 MJLAB_K1_DRIBBLE_TIGHT=1 MJLAB_K1_DRIBBLE_SPRINT=1 MJLAB_K1_DRIBBLE_BANK=$B/k1_dribble_handover_bank.pt" "K1 dribble: tight turns, sprints (1.2-1.8 m/s), half the episodes starting from receive and first-touch hand-overs."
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
run Mjlab-KickPower-Flat-Booster-K1 k1_kick_power "$KICK" policies/k1_kick_v10_handover train_k1_kick_handover.log 1000 "$P MJLAB_K1_KICK_BANK=$B/k1_kick_handover_bank.pt" "K1 kick (ground) from dribble (60%), receive (25%) and first-touch (15%) states."
if [ -n "$LAST" ]; then
  KICK="$LAST"
  for sp in "2.0 4.5" "4.5 7.0"; do
    uv run python scripts/dribbling/check_kick_accuracy.py "$LAST" $sp 2>&1 | grep -a -E "^Kicked|kick angle|speed ratio mean" | grep -a -v "^|"
  done
  env $P uv run python scripts/dribbling/check_stride_kick.py "$LAST" 2>&1 | grep -a -E "RESULT (bank|standing)"
  env $P uv run python scripts/dribbling/check_head_speed.py Mjlab-KickPower-Flat-Booster-K1 "$LAST" 2.0 4.5 2>&1 | grep -a "^RESULT"
fi
run Mjlab-KickAir-Flat-Booster-K1 k1_kick_air "$AIR" policies/k1_kick_air_v6_handover train_k1_kick_air_handover.log 800 "$P MJLAB_K1_KICK_BANK=$B/k1_kick_handover_bank.pt" "K1 air shot from dribble (60%), receive (25%) and first-touch (15%) states."
if [ -n "$LAST" ]; then
  AIR="$LAST"
  for sp in "2.0 4.5" "4.5 7.0"; do
    uv run python scripts/dribbling/check_kick_loft.py "$LAST" $sp 2>&1 | grep -a "^RESULT cmd"
    uv run python scripts/dribbling/check_kick_accuracy.py "$LAST" $sp 2>&1 | grep -a -E "^Kicked|kick angle|speed ratio mean" | grep -a -v "^|"
  done
fi

# 5. First touch and first-time pass: more iterations on long passes. The first
# touch keeps its best checkpoint by test, since v4 collapsed at the end.
run Mjlab-FirstTouch-Flat-Booster-K1 k1_first_touch "$TOUCH" policies/k1_first_touch_v5_long_more train_k1_first_touch_more.log 1000 "" "K1 directional first touch, 1,000 more iterations on passes up to 8 m, from v4's model_25500."
if [ -n "$LAST" ]; then
  echo "[$(date +%H:%M)] picking the first touch checkpoint (1.8-4 m passes)"
  best_of_run Mjlab-FirstTouch-Flat-Booster-K1 k1_first_touch "$TOUCH"
  if [ "$BEST" != "$TOUCH" ]; then cp "$BEST" policies/k1_first_touch_v5_long_more/; TOUCH="policies/k1_first_touch_v5_long_more/$(basename "$BEST")"; echo "Best by test: $(basename "$BEST")" >> policies/k1_first_touch_v5_long_more/README.txt; fi
  echo "  using $TOUCH"
  uv run python scripts/dribbling/check_first_touch.py Mjlab-FirstTouch-Flat-Booster-K1 "$TOUCH" 2>&1 | grep -a "^RESULT"
  LONG_PASS=1 swap Mjlab-FirstTouch-Flat-Booster-K1 "$TOUCH"
fi
run Mjlab-FirstTouchPass-Flat-Booster-K1 k1_first_touch_pass "$PASS" policies/k1_first_touch_pass_v6_long_more train_k1_first_touch_pass_more.log 800 "" "K1 first-time pass, 800 more iterations on passes up to 8 m."
if [ -n "$LAST" ]; then
  PASS="$LAST"
  uv run python scripts/dribbling/check_first_touch.py Mjlab-FirstTouchPass-Flat-Booster-K1 "$LAST" 2>&1 | grep -a "^RESULT"
  LONG_PASS=1 swap Mjlab-FirstTouchPass-Flat-Booster-K1 "$LAST"
fi

handovers
echo "[$(date +%H:%M)] part 3 done"
