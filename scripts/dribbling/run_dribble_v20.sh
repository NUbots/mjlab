#!/usr/bin/env bash
# 2026-11-28: dribble v20 = v15 (model_34299) fine-tuned on the Yolo input as
# measured in NUSim with its camera mount right (MJLAB_K1_YOLO_PROFILE=nusim_robot:
# about 1 cm errors, 10.7 Hz, detection falling off past 1.5 m, latency stretched
# from NUSim's 50-100 ms to the robot's 137-180 ms), with the corrected ball
# contact randomization. v15 passes NUSim with ground truth but not with Yolo, and
# mjlab with the measured profile reproduces that (0.8 m circles 32%). Every
# checkpoint then goes through NUSim's figure of eight with Yolo.
set -uo pipefail
cd "$(dirname "$0")/../.."
V=v20
SRC=policies/k1_dribble_v15_clip_gated/model_34299.pt
DEST=policies/k1_dribble_v20_yolo_measured
LOG=train_k1_dribble_$V.log
TESTS=test_k1_dribble_$V.log
ITERS=${ITERS:-1000}
FLAGS="MJLAB_K1_GAIN_RAMP_ITERS=0 MJLAB_K1_DRIBBLE_CURVES=1 MJLAB_K1_DRIBBLE_TIGHT=1 MJLAB_K1_DRIBBLE_SPRINT=1 MJLAB_K1_DRIBBLE_ARMS_LOW=-0.1,0.5 MJLAB_K1_DRIBBLE_GATED=1 MJLAB_K1_DRIBBLE_BANK=policies/state_banks/k1_dribble_handover_bank_v3.pt MJLAB_K1_BALL_DR=1 MJLAB_K1_YOLO_PROFILE=nusim_robot"
W=~/NUbots_dribble/module/skill/Walk/data/ball_skills
BENCH_CFG=~/NUbots_dribble/module/purpose/DribbleBench/data/config/DribbleBench.yaml

rm -rf logs/rsl_rl/k1_dribble/from_v15_$V; mkdir -p logs/rsl_rl/k1_dribble/from_v15_$V; cp $SRC logs/rsl_rl/k1_dribble/from_v15_$V/
echo "[$(date +%H:%M)] training dribble $V from $SRC" > $TESTS
env $FLAGS MJLAB_K1_YOLO_CAMERA=1 uv run train Mjlab-Dribble-Flat-Booster-K1 --env.scene.num-envs 4096 --agent.resume True --agent.load-run from_v15_$V --agent.load-checkpoint model_34299.pt --agent.max-iterations $ITERS --agent.save-interval 100 --agent.algorithm.entropy-coef 0.0 > $LOG 2>&1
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
