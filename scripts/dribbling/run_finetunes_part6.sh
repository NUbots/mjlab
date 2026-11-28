#!/usr/bin/env bash
# Part 6 (2026-11-20 17:08): one more receive round on long passes before 18:00. Fine-tunes on the real-robot gains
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
rx_score() {  # ckpt -> score: trapped (normal + 5-8 m passes) - 2 x falls (both)
  local a b
  a=$(MJLAB_K1_GAIN_RAMP_ITERS=0 uv run python scripts/dribbling/check_gain_swap.py Mjlab-ReceiveWalk-Flat-Booster-K1 "$1" 2>&1 | grep -a "^RESULT" | tail -1)
  b=$(LONG_PASS=1 MJLAB_K1_GAIN_RAMP_ITERS=0 uv run python scripts/dribbling/check_gain_swap.py Mjlab-ReceiveWalk-Flat-Booster-K1 "$1" 2>&1 | grep -a "^RESULT" | tail -1)
  echo "  $1: normal: $(echo "$a" | grep -o -E 'fell=[0-9]+%|trapped=[0-9.]+' | tr '\n' ' ') long: $(echo "$b" | grep -o -E 'fell=[0-9]+%|trapped=[0-9.]+' | tr '\n' ' ')" >&2
  awk -v a="$a" -v b="$b" 'function g(s,k,  m){ if (match(s, k "=[0-9.]+")) { m=substr(s,RSTART+length(k)+1,RLENGTH-length(k)-1); return m+0 } return -9 }
    BEGIN{ printf "%.4f\n", g(a,"trapped") + g(b,"trapped") - 0.02*(g(a,"fell") + g(b,"fell")) }'
}
RECEIVE=policies/k1_receive_walk_v5_stable/model_19500.pt
run Mjlab-ReceiveWalk-Flat-Booster-K1 k1_receive_walk "$RECEIVE" policies/k1_receive_walk_v6_stable train_k1_receive_v6.log 900 "" "K1 receive, 900 more iterations on passes up to 8 m, from v5's model_19500."
if [ -n "$LAST" ]; then
  best=$RECEIVE; bs=$(rx_score "$RECEIVE")
  for ck in $(ls -dt logs/rsl_rl/k1_receive_walk/2*/ | head -1)model_*.pt; do
    s=$(rx_score "$ck"); if awk -v s="$s" -v b="$bs" 'BEGIN{exit !(s > b)}'; then best=$ck; bs=$s; fi
  done
  echo "  best: $best (score $bs)"
  if [ "$best" != "$RECEIVE" ]; then cp "$best" policies/k1_receive_walk_v6_stable/; echo "Best by test: $(basename "$best")" >> policies/k1_receive_walk_v6_stable/README.txt; RECEIVE="policies/k1_receive_walk_v6_stable/$(basename "$best")"; fi
  echo "  using $RECEIVE"
  uv run python scripts/dribbling/check_receive_walk.py "$RECEIVE" 2>&1 | grep -a -E "RESULT (walking|standing)"
  uv run python scripts/dribbling/check_receive_to_dribble.py "$RECEIVE" policies/k1_dribble_v11_handover/model_33500.pt 2>&1 | grep -a -E "RESULT|Error|Traceback" | tail -6
fi
echo "[$(date +%H:%M)] part 6 done"
