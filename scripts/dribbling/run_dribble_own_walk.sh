#!/usr/bin/env bash
# 2026-11-21: dribble v14 = v13b (model_33700) fine-tuned with 30% of its starts
# from our own walk (k1_walk_v1_own) walking up to a still ball, for a smoother
# walk -> dribble switch; the rest from the receive / first-touch hand-overs as
# before. Same rewards as v13b (arms down at low speed), entropy 0. Every
# checkpoint is tested for arms, speed, figure of eight and walk -> dribble
# (new walk, with smoothness); the pick is made by hand from the log.
set -uo pipefail
cd "$(dirname "$0")/../.."
SRC=policies/k1_dribble_v13b_arms_low/model_33700.pt
WALK=policies/k1_walk_v1_own/model_5999.onnx
DEST=policies/k1_dribble_v14_own_walk
LOG=train_k1_dribble_own_walk.log
FLAGS="MJLAB_K1_GAIN_RAMP_ITERS=0 MJLAB_K1_DRIBBLE_CURVES=1 MJLAB_K1_DRIBBLE_TIGHT=1 MJLAB_K1_DRIBBLE_SPRINT=1 MJLAB_K1_DRIBBLE_ARMS_LOW=-0.1,0.5 MJLAB_K1_DRIBBLE_BANK=policies/state_banks/k1_dribble_handover_bank_v3.pt"
rm -rf logs/rsl_rl/k1_dribble/from_v13b; mkdir -p logs/rsl_rl/k1_dribble/from_v13b; cp $SRC logs/rsl_rl/k1_dribble/from_v13b/
echo "[$(date +%H:%M)] training dribble v14 from $SRC"
env $FLAGS uv run train Mjlab-Dribble-Flat-Booster-K1 --env.scene.num-envs 4096 --agent.resume True --agent.load-run from_v13b --agent.load-checkpoint model_33700.pt --agent.max-iterations 600 --agent.save-interval 100 --agent.algorithm.entropy-coef 0.0 > $LOG 2>&1
if grep -a -q Traceback $LOG; then echo "FAILED"; grep -a -A12 Traceback $LOG | tail -14; exit 1; fi
RUN=$(ls -dt logs/rsl_rl/k1_dribble/2*/ | head -1)
mkdir -p $DEST; cp -r "$RUN"params $DEST/; cp $LOG $DEST/train.log
echo "[$(date +%H:%M)] testing checkpoints of $RUN"
for ck in "$RUN"model_*.pt; do
  echo "== $ck"
  uv run python scripts/dribbling/check_walk_to_dribble.py "$ck" $WALK 2>&1 | grep -a -E "RESULT (after|smooth)" | sed 's/RESULT /  /'
  uv run python scripts/dribbling/check_dribble_arms.py "$ck" 2>&1 | grep -a "RESULT   0.[35] m/s " | sed 's/RESULT   /  /'
  uv run python scripts/dribbling/check_dribble_speed.py "$ck" 2>&1 | grep -a "RESULT   command" | sed 's/RESULT   /  /'
  uv run python scripts/dribbling/demo_figure8.py "$ck" --headless 32 2>&1 | grep -a "^RESULT" | grep -E " 0\.[4568] m \|" | sed 's/RESULT /  /'
done
echo "[$(date +%H:%M)] done"
