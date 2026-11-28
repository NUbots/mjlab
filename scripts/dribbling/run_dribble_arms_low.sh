#!/usr/bin/env bash
# v13b (second try): weight -0.1, deadband 0.5 rad, entropy 0, 600 iterations.
# v13 (weight -0.5, deadband 0.3, entropy 0.002) collapsed: falls from the start.
# 2026-11-20 night: dribble v13 = v11 (model_33500) fine-tuned with the arms kept
# down at low ball speeds (MJLAB_K1_DRIBBLE_ARMS_LOW=weight,deadband: shoulders and elbows past the deadband,
# full below 0.5 m/s, gone by 1.0 m/s). Same setup as v11
# otherwise. Every checkpoint is tested for arms, speed, figure of eight and
# walk -> dribble; the pick is made by hand from the log.
set -uo pipefail
cd "$(dirname "$0")/../.."
SRC=policies/k1_dribble_v11_handover/model_33500.pt
DEST=policies/k1_dribble_v13b_arms_low
LOG=train_k1_dribble_arms_low_b.log
FLAGS="MJLAB_K1_GAIN_RAMP_ITERS=0 MJLAB_K1_DRIBBLE_CURVES=1 MJLAB_K1_DRIBBLE_TIGHT=1 MJLAB_K1_DRIBBLE_SPRINT=1 MJLAB_K1_DRIBBLE_ARMS_LOW=-0.1,0.5 MJLAB_K1_DRIBBLE_BANK=policies/state_banks/k1_dribble_handover_bank.pt"
rm -rf logs/rsl_rl/k1_dribble/from_gains; mkdir -p logs/rsl_rl/k1_dribble/from_gains; cp $SRC logs/rsl_rl/k1_dribble/from_gains/
echo "[$(date +%H:%M)] training dribble v13b from $SRC"
env $FLAGS uv run train Mjlab-Dribble-Flat-Booster-K1 --env.scene.num-envs 8192 --agent.resume True --agent.load-run from_gains --agent.load-checkpoint model_33500.pt --agent.max-iterations 600 --agent.save-interval 100 --agent.algorithm.entropy-coef 0.0 > $LOG 2>&1
if grep -a -q Traceback $LOG; then echo "FAILED"; grep -a -A12 Traceback $LOG | tail -14; exit 1; fi
RUN=$(ls -dt logs/rsl_rl/k1_dribble/2*/ | head -1)
mkdir -p $DEST; cp -r "$RUN"params $DEST/; cp $LOG $DEST/train.log
echo "[$(date +%H:%M)] testing checkpoints of $RUN"
for ck in "$RUN"model_*.pt; do
  echo "== $ck"
  uv run python scripts/dribbling/check_dribble_arms.py "$ck" 2>&1 | grep -a "RESULT   " | sed 's/RESULT   /  /'
  uv run python scripts/dribbling/check_dribble_speed.py "$ck" 2>&1 | grep -a "RESULT   command" | sed 's/RESULT   /  /'
  uv run python scripts/dribbling/demo_figure8.py "$ck" --headless 32 2>&1 | grep -a "^RESULT" | grep -v "not reached" | sed 's/RESULT /  /'
  uv run python scripts/dribbling/check_walk_to_dribble.py "$ck" 2>&1 | grep -a "RESULT after" | sed 's/RESULT /  /'
done
echo "[$(date +%H:%M)] done"
