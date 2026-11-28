#!/usr/bin/env bash
# 2026-11-28: dribble v18 = v16 (model_35798) fine-tuned with the Yolo-like ball
# input, the ball's contacts randomized over corrected ranges (MJLAB_K1_BALL_DR=1;
# v17's ranges let the ball launch itself off the floor in some environments), and
# a ball more than 1.2 m away ending the episode as a failure
# (MJLAB_K1_DRIBBLE_LOSE_M=1.2; before, 3 m as a time-out). With the Yolo-like
# input v16 lost the ball on 20% of 9 s curves against 2% straight
# (check_dribble_curve.py), and failed the figure of eight in mjlab and NUSim.
# Then the NUSim benchmark, then the other five experts (run_experts_yolo.sh).
set -uo pipefail
cd "$(dirname "$0")/../.."
V=v18
SRC=policies/k1_dribble_v16_yolo/model_35798.pt
WALK=policies/k1_walk_v1_own/model_5999.onnx
DEST=policies/k1_dribble_v18_yolo_lose
LOG=train_k1_dribble_$V.log
TESTS=test_k1_dribble_$V.log
ITERS=${ITERS:-1500}
FLAGS="MJLAB_K1_GAIN_RAMP_ITERS=0 MJLAB_K1_DRIBBLE_CURVES=1 MJLAB_K1_DRIBBLE_TIGHT=1 MJLAB_K1_DRIBBLE_SPRINT=1 MJLAB_K1_DRIBBLE_ARMS_LOW=-0.1,0.5 MJLAB_K1_DRIBBLE_GATED=1 MJLAB_K1_DRIBBLE_BANK=policies/state_banks/k1_dribble_handover_bank_v3.pt MJLAB_K1_BALL_DR=1 MJLAB_K1_DRIBBLE_LOSE_M=1.2"

checks() {  # checks <ckpt> <yolo|exact>
  local Y=0; [ "$2" = yolo ] && Y=1
  echo "== $1 ($2 ball input)"
  MJLAB_K1_YOLO_CAMERA=$Y uv run python scripts/dribbling/check_dribble_speed.py "$1" 2>&1 | grep -a "RESULT   command" | sed 's/RESULT   /  /'
  MJLAB_K1_YOLO_CAMERA=$Y uv run python scripts/dribbling/check_dribble_curve.py "$1" 2>&1 | grep -a "^RESULT" | sed 's/RESULT /  curve /'
  MJLAB_K1_YOLO_CAMERA=$Y uv run python scripts/dribbling/demo_figure8.py "$1" --headless 32 2>&1 | grep -a "^RESULT" | grep -E " (2\.0|1\.0|0\.[4568]) m \|" | sed 's/RESULT /  /'
  MJLAB_K1_YOLO_CAMERA=$Y uv run python scripts/dribbling/check_walk_to_dribble.py "$1" $WALK 2>&1 | grep -a -E "RESULT after" | sed 's/RESULT /  /'
  MJLAB_K1_YOLO_CAMERA=$Y uv run python scripts/dribbling/check_stand_squat.py "$1" 2>&1 | grep -a -E "RESULT (trained|stand)" | sed 's/RESULT /  stand-squat /'
}

rm -rf logs/rsl_rl/k1_dribble/from_v16_$V; mkdir -p logs/rsl_rl/k1_dribble/from_v16_$V; cp $SRC logs/rsl_rl/k1_dribble/from_v16_$V/
echo "[$(date +%H:%M)] training dribble $V from $SRC" > $TESTS
env $FLAGS MJLAB_K1_YOLO_CAMERA=1 uv run train Mjlab-Dribble-Flat-Booster-K1 --env.scene.num-envs 4096 --agent.resume True --agent.load-run from_v16_$V --agent.load-checkpoint model_35798.pt --agent.max-iterations $ITERS --agent.save-interval 100 --agent.algorithm.entropy-coef 0.0 > $LOG 2>&1
if grep -a -q Traceback $LOG; then echo "FAILED" >> $TESTS; grep -a -A12 Traceback $LOG | tail -14 >> $TESTS; exit 1; fi
RUN=$(ls -dt logs/rsl_rl/k1_dribble/2*/ | head -1)
mkdir -p $DEST; cp -r "$RUN"params $DEST/; cp $LOG $DEST/train.log
{
  echo "[$(date +%H:%M)] after: checkpoints of $RUN"
  for ck in $(ls "$RUN"model_*.pt | sort -V | awk 'NR % 5 == 0'); do checks "$ck" yolo; done
  LAST=$(ls "$RUN"model_*.pt | sort -V | tail -1)
  checks "$LAST" yolo
  checks "$LAST" exact
  cp "$LAST" $DEST/
  uv run python scripts/dribbling/export_onnx.py Mjlab-Dribble-Flat-Booster-K1 $DEST/$(basename "$LAST") 2>&1 | tail -1
  if docker ps --format '{{.Image}}' | grep -q '^k1sim'; then
    echo "NUSim is in use; skipped the NUSim benchmark"
  else
    W=~/NUbots_dribble/module/skill/Walk/data/ball_skills
    cp $DEST/$(basename "$LAST" .pt).onnx $W/dribble.onnx
    for c in "yolo vision false" "truth localisation true"; do
      set -- $c
      (cd ~/nusim_dribble_test && ./run_bench.sh bench_${V}_$1 $2 $3 > /dev/null 2>&1)
      echo "== NUSim, $V $(basename "$LAST"), ball input $1"
      sed 's/.*BENCH SUMMARY //' ~/nusim_dribble_test/bench_${V}_$1_summary.txt | grep -v ====
    done
    cp $W/dribble_v13b.onnx $W/dribble.onnx
  fi
  echo "[$(date +%H:%M)] done"
} >> $TESTS 2>&1
echo "[$(date +%H:%M)] starting the expert queue" >> $TESTS
bash scripts/dribbling/run_experts_yolo.sh
