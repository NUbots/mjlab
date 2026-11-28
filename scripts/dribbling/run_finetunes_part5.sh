#!/usr/bin/env bash
# Part 5 (2026-11-20 15:35): takes over from part 4 during its air shot. Same settings. Fine-tunes on the real-robot gains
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
RECEIVE=policies/k1_receive_walk_v5_stable/model_19500.pt
DRIBBLE=policies/k1_dribble_v11_handover/model_33500.pt
KICK=policies/k1_kick_v10_handover/model_40493.pt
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

# 1. Air shot (started by part 4 at 15:13, 800 iterations).
while tmux has-session -t "=train" 2>/dev/null; do sleep 60; done
log=train_k1_kick_air_handover.log; dest=policies/k1_kick_air_v6_handover
if grep -a -q Traceback $log; then echo "[$(date +%H:%M)] FAILED: $log"; else
  run_dir=$(ls -dt logs/rsl_rl/k1_kick_air/2*/ | head -1); ckpt=$(ls -t "$run_dir"model_*.pt | head -1)
  mkdir -p $dest; cp "$ckpt" $dest/; cp "$run_dir"*.onnx $dest/ 2>/dev/null; cp -r "$run_dir"params $dest/; cp $log $dest/train.log
  echo "K1 air shot from dribble (60%), receive (25%) and first-touch (15%) states, 800 iterations from $AIR, entropy 0.002. Note: its dribble states came from dribble v11's final checkpoint, which was worse than model_33500. Source $run_dir $(basename "$ckpt"). Saved $(date)." > $dest/README.txt
  echo "[$(date +%H:%M)] saved to $dest"
  AIR="$dest/$(basename "$ckpt")"
  for sp in "2.0 4.5" "4.5 7.0"; do
    uv run python scripts/dribbling/check_kick_loft.py "$AIR" $sp 2>&1 | grep -a "^RESULT cmd"
    uv run python scripts/dribbling/check_kick_accuracy.py "$AIR" $sp 2>&1 | grep -a -E "^Kicked|kick angle|speed ratio mean" | grep -a -v "^|"
  done
fi

# 2. Dribble states from dribble v11 (model_33500); kick tests from them.
echo "[$(date +%H:%M)] recording the dribble state bank from $DRIBBLE"
env $C uv run python scripts/dribbling/collect_state_bank.py "$DRIBBLE" 2>&1 | grep -a -i -E "saved|Traceback" | tail -2
uv run python scripts/dribbling/merge_state_banks.py $B/k1_kick_handover_bank.pt $B/k1_dribble_bank.pt:0.6 $B/k1_receive_handover_bank.pt:0.25 $B/k1_first_touch_handover_bank.pt:0.15 2>&1 | tail -1
echo "[$(date +%H:%M)] kick v10 from dribble v11 states"
env $P uv run python scripts/dribbling/check_stride_kick.py "$KICK" 2>&1 | grep -a -E "RESULT (bank|standing)"

# 3. First touch and first-time pass: more iterations on long passes, best checkpoint by test.
for spec in "Mjlab-FirstTouch-Flat-Booster-K1 k1_first_touch TOUCH policies/k1_first_touch_v5_long_more train_k1_first_touch_more.log 1000" \
            "Mjlab-FirstTouchPass-Flat-Booster-K1 k1_first_touch_pass PASS policies/k1_first_touch_pass_v6_long_more train_k1_first_touch_pass_more.log 800"; do
  read -r task exp var dest log iters <<< "$spec"
  src=${!var}
  run $task $exp "$src" $dest $log $iters "" "$task: $iters more iterations on passes up to 8 m, from $src."
  if [ -n "$LAST" ]; then
    echo "[$(date +%H:%M)] picking the checkpoint (1.8-4 m passes)"
    best_of_run $task $exp "$src"
    if [ "$BEST" != "$src" ]; then cp "$BEST" $dest/; printf -v $var '%s' "$dest/$(basename "$BEST")"; echo "Best by test: $(basename "$BEST")" >> $dest/README.txt; fi
    echo "  using ${!var}"
    uv run python scripts/dribbling/check_first_touch.py $task "${!var}" 2>&1 | grep -a "^RESULT"
    LONG_PASS=1 swap $task "${!var}"
  fi
done

handovers
echo "[$(date +%H:%M)] part 5 done"
