#!/usr/bin/env bash
# 2026-11-20 evening: dribble v12 = v11 (model_33500) fine-tuned with walk-approach
# hand-overs added to its starts (35% receive, 35% first touch, 30% walking up to
# a still ball), entropy 0.002, checkpoints every 200 iterations, best picked by
# test: falls and ball speed at 1.0-1.8 m/s, then walk -> dribble.
set -uo pipefail
cd "$(dirname "$0")/../.."
SRC=policies/k1_dribble_v11_handover/model_33500.pt
DEST=policies/k1_dribble_v12_walk_approach
LOG=train_k1_dribble_walk_approach.log
FLAGS="MJLAB_K1_GAIN_RAMP_ITERS=0 MJLAB_K1_DRIBBLE_CURVES=1 MJLAB_K1_DRIBBLE_TIGHT=1 MJLAB_K1_DRIBBLE_SPRINT=1 MJLAB_K1_DRIBBLE_BANK=policies/state_banks/k1_dribble_handover_bank_v2.pt"
rm -rf logs/rsl_rl/k1_dribble/from_gains; mkdir -p logs/rsl_rl/k1_dribble/from_gains; cp $SRC logs/rsl_rl/k1_dribble/from_gains/
echo "[$(date +%H:%M)] training dribble v12 from $SRC"
env $FLAGS uv run train Mjlab-Dribble-Flat-Booster-K1 --env.scene.num-envs 8192 --agent.resume True --agent.load-run from_gains --agent.load-checkpoint model_33500.pt --agent.max-iterations 800 --agent.save-interval 200 --agent.algorithm.entropy-coef 0.002 > $LOG 2>&1
if grep -a -q Traceback $LOG; then echo "FAILED"; grep -a -A12 Traceback $LOG | tail -14; exit 1; fi
RUN=$(ls -dt logs/rsl_rl/k1_dribble/2*/ | head -1)
mkdir -p $DEST; cp -r "$RUN"params $DEST/; cp $LOG $DEST/train.log
echo "[$(date +%H:%M)] testing checkpoints of $RUN"
for ck in $SRC "$RUN"model_*.pt; do
  echo "== $ck"
  uv run python scripts/dribbling/check_dribble_speed.py "$ck" 2>&1 | grep -a "RESULT   command" | sed 's/RESULT   /  /'
  uv run python scripts/dribbling/check_walk_to_dribble.py "$ck" 2>&1 | grep -a "RESULT after" | sed 's/RESULT /  /'
done
echo "[$(date +%H:%M)] done"
