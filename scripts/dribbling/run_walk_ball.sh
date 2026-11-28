#!/usr/bin/env bash
# 2026-11-27: agile walk on the ball skills' interface (Mjlab-WalkBall-Flat-
# Booster-K1): all 22 joints with the head watching the ball, the ball camera
# input, real-robot gains; twist command up to 2 m/s forward, 0.8 sideways,
# 2.5 rad/s turning, changing every 1.5-5 s. From scratch (its input and
# output differ from walk v1's), 8,000 iterations. Waits for student v2's
# session (sv2) so the GPU runs one job. The last checkpoints are tested on
# twist tracking; the pick is made by hand.
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG=train_k1_walk_ball.log
DEST=policies/k1_walk_ball_v1_agile
while tmux has-session -t sv2 2>/dev/null; do sleep 60; done
echo "[$(date +%H:%M)] training the agile walk"
MJLAB_K1_GAIN_RAMP_ITERS=0 uv run train Mjlab-WalkBall-Flat-Booster-K1 --env.scene.num-envs 4096 --agent.max-iterations 8000 --agent.save-interval 500 > $LOG 2>&1
if grep -a -q Traceback $LOG; then echo "FAILED"; grep -a -A12 Traceback $LOG | tail -14; exit 1; fi
RUN=$(ls -dt logs/rsl_rl/k1_walk_ball/2*/ | head -1)
mkdir -p $DEST; cp -r "$RUN"params $DEST/; cp $LOG $DEST/train.log
echo "[$(date +%H:%M)] testing $RUN"
WALK_TASK=Mjlab-WalkBall-Flat-Booster-K1 uv run python scripts/dribbling/check_own_walk.py $(ls -v "$RUN"model_*.pt | tail -4) 2>&1 | grep -a "^RESULT"
echo "[$(date +%H:%M)] done"
