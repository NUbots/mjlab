#!/usr/bin/env bash
# 2026-11-28: the other five ball-skill experts fine-tuned on the Yolo-like ball
# input (MJLAB_K1_YOLO_CAMERA=1), as dribble v16 was (run_dribble_yolo.sh). Each
# starts from the checkpoint NUbots runs (tumminello/dribble BallSkills.yaml),
# with the settings it was trained with, and is checked before and after with
# the Yolo-like input. Ball contacts randomized (corrected ranges, as dribble v18). Runs
# after dribble v18 (run_dribble_v18.sh).
set -uo pipefail
cd "$(dirname "$0")/../.."
B=policies/state_banks
P="MJLAB_K1_POWER_SPEED=4.5,7.0"
ITERS=${ITERS:-800}
TESTS=test_k1_experts_yolo.log
Y="MJLAB_K1_YOLO_CAMERA=1"
DR="MJLAB_K1_BALL_DR=1"  # ball contacts randomized over a range that takes in NUSim (as dribble v17)

check() {  # check <name> <ckpt>
  case $1 in
    receive)
      env $Y uv run python scripts/dribbling/check_receive_walk.py "$2" 2>&1 | grep -a -E "RESULT (walking|standing)" ;;
    kick | kick_air)
      for sp in "2.0 4.5" "4.5 7.0"; do
        env $Y $P uv run python scripts/dribbling/check_kick_accuracy.py "$2" $sp 2>&1 | grep -a -E "^Kicked|kick angle|speed ratio mean" | grep -a -v "^|"
      done ;;
    first_touch)
      env $Y uv run python scripts/dribbling/check_first_touch.py Mjlab-FirstTouch-Flat-Booster-K1 "$2" 2>&1 | grep -a "^RESULT" ;;
    first_pass)
      env $Y uv run python scripts/dribbling/check_first_touch.py Mjlab-FirstTouchPass-Flat-Booster-K1 "$2" 2>&1 | grep -a "^RESULT" ;;
  esac
}

finetune() {  # finetune <name> <task> <experiment> <src.pt> <dest dir> <flags>
  local name=$1 task=$2 exp=$3 src=$4 dest=$5 flags=$6
  local log=train_k1_${name}_yolo.log
  echo "[$(date +%H:%M)] ===== $name: before ($src, Yolo-like input)"
  check $name "$src"
  rm -rf logs/rsl_rl/$exp/from_yolo; mkdir -p logs/rsl_rl/$exp/from_yolo; cp "$src" logs/rsl_rl/$exp/from_yolo/
  echo "[$(date +%H:%M)] training $name"
  env MJLAB_K1_GAIN_RAMP_ITERS=0 $Y $DR $flags uv run train $task --env.scene.num-envs 8192 \
    --agent.resume True --agent.load-run from_yolo --agent.load-checkpoint "$(basename "$src")" \
    --agent.max-iterations $ITERS --agent.save-interval 100 --agent.algorithm.entropy-coef 0.002 > $log 2>&1
  if grep -a -q Traceback $log; then echo "FAILED"; grep -a -A12 Traceback $log | tail -14; return; fi
  local run; run=$(ls -dt logs/rsl_rl/$exp/2*/ | head -1)
  mkdir -p "$dest"; cp -r "$run"params "$dest"/; cp $log "$dest"/train.log
  for ck in $(ls "$run"model_*.pt | sort -V | awk 'NR % 4 == 0'; ls "$run"model_*.pt | sort -V | tail -1); do
    echo "[$(date +%H:%M)] ===== $name: after, $ck"
    check $name "$ck"
  done
}

{
  finetune receive Mjlab-ReceiveWalk-Flat-Booster-K1 k1_receive_walk \
    policies/k1_receive_walk_v5_stable/model_19500.pt policies/k1_receive_walk_v7_yolo ""
  finetune first_touch Mjlab-FirstTouch-Flat-Booster-K1 k1_first_touch \
    policies/k1_first_touch_v5_aim/model_26999.pt policies/k1_first_touch_v6_yolo "MJLAB_K1_TOUCH_AIM=1"
  finetune first_pass Mjlab-FirstTouchPass-Flat-Booster-K1 k1_first_touch_pass \
    policies/k1_first_touch_pass_v6_long_more/model_34290.pt policies/k1_first_touch_pass_v7_yolo ""
  finetune kick Mjlab-KickPower-Flat-Booster-K1 k1_kick_power \
    policies/k1_kick_v10_handover/model_40493.pt policies/k1_kick_v11_yolo \
    "$P MJLAB_K1_KICK_BANK=$B/k1_kick_handover_bank.pt"
  finetune kick_air Mjlab-KickAir-Flat-Booster-K1 k1_kick_air \
    policies/k1_kick_air_v6_handover/model_43292.pt policies/k1_kick_air_v7_yolo \
    "$P MJLAB_K1_KICK_BANK=$B/k1_kick_handover_bank.pt"
  echo "[$(date +%H:%M)] all done"
} > $TESTS 2>&1
