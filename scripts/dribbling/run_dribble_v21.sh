#!/usr/bin/env bash
# 2026-11-28: dribble v21 = v20's recipe (v15 + the NUSim-measured Yolo profile with
# robot latency, corrected ball contact randomization) with the actuator delay
# randomized over 0-60 ms (MJLAB_K1_DELAY_LAG=0,12; the K1 default is 10-40 ms) and
# a lower learning rate (3e-4) for 600 iterations, saved every 50. v20's early
# checkpoints did best in NUSim and its later ones drifted from what NUSim's
# dynamics allow, so this one stays nearer v15. Every checkpoint then goes through
# NUSim's figure of eight with Yolo.
set -uo pipefail
cd "$(dirname "$0")/../.."
V=v21
SRC=policies/k1_dribble_v15_clip_gated/model_34299.pt
DEST=policies/k1_dribble_v21_yolo_measured_delay
LOG=train_k1_dribble_$V.log
TESTS=test_k1_dribble_$V.log
ITERS=${ITERS:-600}
FLAGS="MJLAB_K1_GAIN_RAMP_ITERS=0 MJLAB_K1_DRIBBLE_CURVES=1 MJLAB_K1_DRIBBLE_TIGHT=1 MJLAB_K1_DRIBBLE_SPRINT=1 MJLAB_K1_DRIBBLE_ARMS_LOW=-0.1,0.5 MJLAB_K1_DRIBBLE_GATED=1 MJLAB_K1_DRIBBLE_BANK=policies/state_banks/k1_dribble_handover_bank_v3.pt MJLAB_K1_BALL_DR=1 MJLAB_K1_YOLO_PROFILE=nusim_robot MJLAB_K1_DELAY_LAG=0,12"
W=~/NUbots_dribble/module/skill/Walk/data/ball_skills
BENCH_CFG=~/NUbots_dribble/module/purpose/DribbleBench/data/config/DribbleBench.yaml

rm -rf logs/rsl_rl/k1_dribble/from_v15_$V; mkdir -p logs/rsl_rl/k1_dribble/from_v15_$V; cp $SRC logs/rsl_rl/k1_dribble/from_v15_$V/
echo "[$(date +%H:%M)] training dribble $V from $SRC" > $TESTS
env $FLAGS MJLAB_K1_YOLO_CAMERA=1 uv run train Mjlab-Dribble-Flat-Booster-K1 --env.scene.num-envs 4096 --agent.resume True --agent.load-run from_v15_$V --agent.load-checkpoint model_34299.pt --agent.max-iterations $ITERS --agent.save-interval 50 --agent.algorithm.learning-rate 3e-4 --agent.algorithm.desired-kl 0.005 --agent.algorithm.entropy-coef 0.0 > $LOG 2>&1
if grep -a -q Traceback $LOG; then echo "FAILED" >> $TESTS; grep -a -A12 Traceback $LOG | tail -14 >> $TESTS; exit 1; fi
RUN=$(ls -dt logs/rsl_rl/k1_dribble/2*/ | head -1)
mkdir -p $DEST; cp -r "$RUN"params $DEST/; cp $LOG $DEST/train.log
# NUSim figure of eight only, 2 trials at each of 0.8 and 0.5 m
sed -i 's/^straight_repeats: .*/straight_repeats: 0/; s/^figure8_radii: .*/figure8_radii: [0.8, 0.5]/; s/^figure8_repeats: .*/figure8_repeats: 2/; s/^walk_to_dribble_repeats: .*/walk_to_dribble_repeats: 0/' $BENCH_CFG
{
  echo "[$(date +%H:%M)] NUSim figure of eight (Yolo) for each checkpoint of $RUN"
  for ck in $(ls "$RUN"model_*.pt | sort -V); do
    if docker ps --format '{{.Image}}' | grep -q '^k1sim'; then echo "NUSim is in use; stopping the sweep"; break; fi
    uv run python scripts/dribbling/export_onnx.py Mjlab-Dribble-Flat-Booster-K1 "$ck" > /dev/null 2>&1
    cp "${ck%.pt}.onnx" $W/dribble.onnx
    n=$(basename "$ck" .pt)
    (cd ~/nusim_dribble_test && timeout 900 ./run_bench.sh ${V}_${n}_yolo vision false > /dev/null 2>&1 < /dev/null)
    echo "$n: $(sed 's/.*SUMMARY //' ~/nusim_dribble_test/${V}_${n}_yolo_summary.txt | grep figure8 | tr '\n' ' ')"
  done
  cp $W/dribble_v13b.onnx $W/dribble.onnx
  echo "[$(date +%H:%M)] done"
} >> $TESTS 2>&1
