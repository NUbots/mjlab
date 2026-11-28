#!/usr/bin/env bash
# 2026-11-27: student v2 = student v1 (logs/student/k1_ball_skills/
# 2026-11-27_08-43-42/student_2999.pt) trained 2,000 more DAgger iterations
# with the first 100 steps of each episode (reset and hand-over starts, where
# v1's remaining error and falls begin) weighted 3x in the loss, and the
# learning rate decayed linearly to 1e-4. Each 500th checkpoint is scored
# against the experts (eval_student.py); the last, with v1's last and the
# experts, gets 100 attempts on the receive -> slalom -> shot course.
set -uo pipefail
cd "$(dirname "$0")/../.."
SRC=logs/student/k1_ball_skills/2026-11-27_08-43-42/student_2999.pt
DIR=logs/student/k1_ball_skills/v2_early_weight
LOG=train_k1_student_v2.log
echo "[$(date +%H:%M)] student v2 from $SRC"
uv run python scripts/dribbling/train_student.py --resume $SRC --iterations 5000 --early-weight 2 --lr-final 1e-4 --log-dir $DIR > $LOG 2>&1
if grep -a -q Traceback $LOG; then echo "FAILED"; grep -a -A12 Traceback $LOG | tail -14; exit 1; fi
for n in 3499 3999 4499 4999; do
  echo "== student_$n"
  uv run python scripts/dribbling/eval_student.py $DIR/student_$n.pt 512 play 2>&1 | grep -aE "^RESULT|Traceback"
done
# The chain course varies a lot between runs of one policy (27/40 and 38/40
# goals for student v1 iteration 1999), so the final comparison uses 100.
echo "== 100 attempts each: experts, student v1 final, student v2 final"
uv run python scripts/dribbling/demo_receive_dribble_shoot.py policies/k1_receive_walk_v5_stable/model_19500.pt policies/k1_dribble_v13b_arms_low/model_33700.pt policies/k1_kick_v10_handover/model_40493.pt --headless 100 2>&1 | grep -aE "^RESULT|Traceback" | sed 's/^/experts /'
uv run python scripts/dribbling/demo_student_chain.py $SRC --headless 100 2>&1 | grep -aE "^RESULT|Traceback" | sed 's/^/student_v1_2999 /'
uv run python scripts/dribbling/demo_student_chain.py $DIR/student_4999.pt --headless 100 2>&1 | grep -aE "^RESULT|Traceback" | sed 's/^/student_v2_4999 /'
echo "[$(date +%H:%M)] done"
