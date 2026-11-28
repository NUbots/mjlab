#!/usr/bin/env bash
# 2026-11-28: dribble v17 = v16 (model_35798) fine-tuned further with the ball's
# contacts randomized (MJLAB_K1_BALL_DR=1): v16 fixed straight dribbling with Yolo
# in NUSim but failed every figure of eight there even with ground-truth ball input,
# where NUSim's ball (stiffer, grippier foot contact, less spin friction) differs
# from mjlab's. Then the last checkpoint goes through the NUSim benchmark.
# (v16 header follows.)
# 2026-11-28: dribble v16 = v15 (model_34299) fine-tuned on the Yolo-like ball input
# (MJLAB_K1_YOLO_CAMERA=1, mdp.ball_camera_yolo_observation): detections 60-180 ms
# late at 12-25 Hz, held up to 0.3 s as NUbots' skill::Walk does, with noise, bias,
# misses and blind spells. On hardware and in NUSim the v13b/v15 dribble ran blind
# or nearly so and squatted, fell or mishit. Otherwise v15's settings.
# The checks run with the Yolo-like input ("yolo"); the last checkpoint also with
# the exact camera ("exact") to see nothing else regressed.
set -uo pipefail
cd "$(dirname "$0")/../.."
SRC=policies/k1_dribble_v16_yolo/model_35798.pt
WALK=policies/k1_walk_v1_own/model_5999.onnx
DEST=policies/k1_dribble_v17_yolo_balldr
LOG=train_k1_dribble_yolo_balldr.log
TESTS=test_k1_dribble_yolo_balldr.log
ITERS=${ITERS:-1500}
FLAGS="MJLAB_K1_GAIN_RAMP_ITERS=0 MJLAB_K1_DRIBBLE_CURVES=1 MJLAB_K1_DRIBBLE_TIGHT=1 MJLAB_K1_DRIBBLE_SPRINT=1 MJLAB_K1_DRIBBLE_ARMS_LOW=-0.1,0.5 MJLAB_K1_DRIBBLE_GATED=1 MJLAB_K1_DRIBBLE_BANK=policies/state_banks/k1_dribble_handover_bank_v3.pt"

checks() {  # checks <ckpt> <yolo|exact>
  local Y=0; [ "$2" = yolo ] && Y=1
  echo "== $1 ($2 ball input)"
  MJLAB_K1_YOLO_CAMERA=$Y uv run python scripts/dribbling/check_dribble_speed.py "$1" 2>&1 | grep -a "RESULT   command" | sed 's/RESULT   /  /'
  MJLAB_K1_YOLO_CAMERA=$Y uv run python scripts/dribbling/demo_figure8.py "$1" --headless 32 2>&1 | grep -a "^RESULT" | grep -E " 0\.[4568] m \|" | sed 's/RESULT /  /'
  MJLAB_K1_YOLO_CAMERA=$Y uv run python scripts/dribbling/check_walk_to_dribble.py "$1" $WALK 2>&1 | grep -a -E "RESULT after" | sed 's/RESULT /  /'
  MJLAB_K1_YOLO_CAMERA=$Y uv run python scripts/dribbling/check_stand_squat.py "$1" 2>&1 | grep -a -E "RESULT (trained|stand)" | sed 's/RESULT /  stand-squat /'
}

{
  echo "[$(date +%H:%M)] before: v16 with the Yolo-like input"
  checks $SRC yolo
} > $TESTS 2>&1

rm -rf logs/rsl_rl/k1_dribble/from_v16_v17; mkdir -p logs/rsl_rl/k1_dribble/from_v16_v17; cp $SRC logs/rsl_rl/k1_dribble/from_v16_v17/
echo "[$(date +%H:%M)] training dribble v17 from $SRC" >> $TESTS
env $FLAGS MJLAB_K1_YOLO_CAMERA=1 MJLAB_K1_BALL_DR=1 uv run train Mjlab-Dribble-Flat-Booster-K1 --env.scene.num-envs 4096 --agent.resume True --agent.load-run from_v16_v17 --agent.load-checkpoint model_35798.pt --agent.max-iterations $ITERS --agent.save-interval 100 --agent.algorithm.entropy-coef 0.0 > $LOG 2>&1
if grep -a -q Traceback $LOG; then echo "FAILED" >> $TESTS; grep -a -A12 Traceback $LOG | tail -14 >> $TESTS; exit 1; fi
RUN=$(ls -dt logs/rsl_rl/k1_dribble/2*/ | head -1)
mkdir -p $DEST; cp -r "$RUN"params $DEST/; cp $LOG $DEST/train.log
{
  echo "[$(date +%H:%M)] after: checkpoints of $RUN"
  for ck in $(ls "$RUN"model_*.pt | sort -V | awk 'NR % 3 == 0'); do checks "$ck" yolo; done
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
      (cd ~/nusim_dribble_test && ./run_bench.sh bench_v17_$1 $2 $3 > /dev/null 2>&1)
      echo "== NUSim, v17 $(basename "$LAST"), ball input $1"
      sed 's/.*BENCH SUMMARY //' ~/nusim_dribble_test/bench_v17_$1_summary.txt | grep -v ====
    done
    cp $W/dribble_v13b.onnx $W/dribble.onnx
  fi
  echo "[$(date +%H:%M)] done"
} >> $TESTS 2>&1
