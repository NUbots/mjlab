#!/usr/bin/env bash
# 2026-11-28: dribble v16 = v15 (model_34299) fine-tuned on the Yolo-like ball input
# (MJLAB_K1_YOLO_CAMERA=1, mdp.ball_camera_yolo_observation): detections 60-180 ms
# late at 12-25 Hz, held up to 0.3 s as NUbots' skill::Walk does, with noise, bias,
# misses and blind spells. On hardware and in NUSim the v13b/v15 dribble ran blind
# or nearly so and squatted, fell or mishit. Otherwise v15's settings.
# The checks run with the Yolo-like input ("yolo"); the last checkpoint also with
# the exact camera ("exact") to see nothing else regressed.
set -uo pipefail
cd "$(dirname "$0")/../.."
SRC=policies/k1_dribble_v15_clip_gated/model_34299.pt
WALK=policies/k1_walk_v1_own/model_5999.onnx
DEST=policies/k1_dribble_v16_yolo
LOG=train_k1_dribble_yolo.log
TESTS=test_k1_dribble_yolo.log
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
  echo "[$(date +%H:%M)] before: v15 with the Yolo-like input"
  checks $SRC yolo
} > $TESTS 2>&1

rm -rf logs/rsl_rl/k1_dribble/from_v15_v16; mkdir -p logs/rsl_rl/k1_dribble/from_v15_v16; cp $SRC logs/rsl_rl/k1_dribble/from_v15_v16/
echo "[$(date +%H:%M)] training dribble v16 from $SRC" >> $TESTS
env $FLAGS MJLAB_K1_YOLO_CAMERA=1 uv run train Mjlab-Dribble-Flat-Booster-K1 --env.scene.num-envs 4096 --agent.resume True --agent.load-run from_v15_v16 --agent.load-checkpoint model_34299.pt --agent.max-iterations $ITERS --agent.save-interval 100 --agent.algorithm.entropy-coef 0.0 > $LOG 2>&1
if grep -a -q Traceback $LOG; then echo "FAILED" >> $TESTS; grep -a -A12 Traceback $LOG | tail -14 >> $TESTS; exit 1; fi
RUN=$(ls -dt logs/rsl_rl/k1_dribble/2*/ | head -1)
mkdir -p $DEST; cp -r "$RUN"params $DEST/; cp $LOG $DEST/train.log
{
  echo "[$(date +%H:%M)] after: checkpoints of $RUN"
  for ck in $(ls "$RUN"model_*.pt | sort -V | awk 'NR % 3 == 0'); do checks "$ck" yolo; done
  LAST=$(ls "$RUN"model_*.pt | sort -V | tail -1)
  checks "$LAST" yolo
  checks "$LAST" exact
  echo "[$(date +%H:%M)] done"
} >> $TESTS 2>&1
