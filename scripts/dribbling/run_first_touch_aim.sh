#!/usr/bin/env bash
# 2026-11-20 evening: directional first touch v5 = v4 (model_25500) fine-tuned
# with the aim fix (MJLAB_K1_TOUCH_AIM=1: velocity tolerance 0.4 x commanded speed,
# direction also scored 0.2-0.4 s after the touch), entropy 0.002, checkpoints
# every 250 iterations, best picked by share within 20 deg on the play passes.
set -uo pipefail
cd "$(dirname "$0")/../.."
while tmux has-session -t "=train" 2>/dev/null; do sleep 60; done
SRC=policies/k1_first_touch_v4_real_gains_long/model_25500.pt
DEST=policies/k1_first_touch_v5_aim
LOG=train_k1_first_touch_aim.log
TASK=Mjlab-FirstTouch-Flat-Booster-K1
rm -rf logs/rsl_rl/k1_first_touch/from_gains; mkdir -p logs/rsl_rl/k1_first_touch/from_gains; cp $SRC logs/rsl_rl/k1_first_touch/from_gains/
echo "[$(date +%H:%M)] training first touch v5 (aim fix) from $SRC"
env MJLAB_K1_GAIN_RAMP_ITERS=0 MJLAB_K1_TOUCH_AIM=1 uv run train $TASK --env.scene.num-envs 8192 --agent.resume True --agent.load-run from_gains --agent.load-checkpoint model_25500.pt --agent.max-iterations 1500 --agent.save-interval 250 --agent.algorithm.entropy-coef 0.002 > $LOG 2>&1
if grep -a -q Traceback $LOG; then echo "FAILED"; grep -a -A12 Traceback $LOG | tail -14; exit 1; fi
RUN=$(ls -dt logs/rsl_rl/k1_first_touch/2*/ | head -1)
mkdir -p $DEST; cp -r "$RUN"params $DEST/; cp $LOG $DEST/train.log
echo "[$(date +%H:%M)] testing checkpoints of $RUN"
best=$SRC; bw=-1
for ck in $SRC "$RUN"model_*.pt; do
  out=$(uv run python scripts/dribbling/diagnose_first_touch.py $TASK "$ck" 2>&1 | grep -a "^RESULT")
  line=$(echo "$out" | grep "RESULT all")
  w=$(echo "$line" | sed -E 's/.*within 20 deg ([0-9]+)%.*/\1/')
  echo "== $ck: $line"
  echo "$out" | grep "commanded speed" | sed 's/RESULT   /    /'
  if [ -n "$w" ] && [ "$w" -gt "$bw" ]; then best=$ck; bw=$w; fi
done
echo "best: $best ($bw% within 20 deg)"
if [ "$best" != "$SRC" ]; then cp "$best" $DEST/; fi
B=$DEST/$(basename "$best"); [ -f "$B" ] || B=$best
echo "K1 directional first touch v5: aim fix (MJLAB_K1_TOUCH_AIM=1), from $SRC, entropy 0.002. Best by test: $(basename "$best") ($bw% within 20 deg on play passes). Source $RUN. $(date)" > $DEST/README.txt
uv run python scripts/dribbling/check_first_touch.py $TASK "$B" 2>&1 | grep -a "^RESULT"
LONG_PASS=1 MJLAB_K1_GAIN_RAMP_ITERS=0 uv run python scripts/dribbling/check_gain_swap.py $TASK "$B" 2>&1 | grep -a "^RESULT"
uv run python scripts/dribbling/check_handover_walk_skill.py $TASK "$B" 0.5 1.2 2>&1 | grep -a "^RESULT"
uv run python scripts/dribbling/check_handover_touch_dribble.py "$B" policies/k1_dribble_v11_handover/model_33500.pt 2>&1 | grep -a "^RESULT"
[ "$best" != "$SRC" ] && uv run python scripts/dribbling/export_onnx.py $TASK "$B" 2>&1 | grep -a Exported
echo "[$(date +%H:%M)] done"
