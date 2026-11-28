#!/usr/bin/env bash
# 2026-11-27: dribble v15 = v13b (model_33700) fine-tuned with the two fixes
# from the MESSI review: raw actions clipped to +-30 (rl_cfg.py; v13b and v14
# had a last-action feedback runaway that sent action_rate_l2 to -1e4 and the
# value loss to 1e12) and MJLAB_K1_DRIBBLE_GATED=1 (ball-velocity match only
# while the ball is near; sideways ball drift penalised more). Otherwise the
# v13b settings and hand-over bank. Every checkpoint gets v14's tests; the pick
# is made by hand from the log. Compare the training log's Mean value loss and
# Episode_Reward/action_rate_l2 with v14's (train_k1_dribble_own_walk.log).
set -uo pipefail
cd "$(dirname "$0")/../.."
SRC=policies/k1_dribble_v13b_arms_low/model_33700.pt
WALK=policies/k1_walk_v1_own/model_5999.onnx
DEST=policies/k1_dribble_v15_clip_gated
LOG=train_k1_dribble_clip_gated.log
FLAGS="MJLAB_K1_GAIN_RAMP_ITERS=0 MJLAB_K1_DRIBBLE_CURVES=1 MJLAB_K1_DRIBBLE_TIGHT=1 MJLAB_K1_DRIBBLE_SPRINT=1 MJLAB_K1_DRIBBLE_ARMS_LOW=-0.1,0.5 MJLAB_K1_DRIBBLE_GATED=1 MJLAB_K1_DRIBBLE_BANK=policies/state_banks/k1_dribble_handover_bank_v3.pt"
rm -rf logs/rsl_rl/k1_dribble/from_v13b_v15; mkdir -p logs/rsl_rl/k1_dribble/from_v13b_v15; cp $SRC logs/rsl_rl/k1_dribble/from_v13b_v15/
echo "[$(date +%H:%M)] training dribble v15 from $SRC"
env $FLAGS uv run train Mjlab-Dribble-Flat-Booster-K1 --env.scene.num-envs 4096 --agent.resume True --agent.load-run from_v13b_v15 --agent.load-checkpoint model_33700.pt --agent.max-iterations 600 --agent.save-interval 100 --agent.algorithm.entropy-coef 0.0 > $LOG 2>&1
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
