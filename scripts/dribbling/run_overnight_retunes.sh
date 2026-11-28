#!/usr/bin/env bash
# Retunes chosen from the 2026-11-19 hand-over tests: the kick's head speed
# (still over the motor limit in ~20% of kicks) and the directional first
# touch (the least accurate link). Then the affected tests again.
set -uo pipefail
cd "$(dirname "$0")/../.."
P="MJLAB_K1_POWER_SPEED=4.5,7.0"
run() {  # task exp src dest log iters envs description
  local task=$1 exp=$2 src=$3 dest=$4 log=$5 iters=$6 envs=$7 what=$8
  rm -rf "logs/rsl_rl/$exp/from_retune"; mkdir -p "logs/rsl_rl/$exp/from_retune"; cp "$src" "logs/rsl_rl/$exp/from_retune/"
  echo "[$(date +%H:%M)] starting: $what (from $src)"
  tmux new-session -d -s train "cd $(pwd) && $envs uv run train $task --env.scene.num-envs 8192 --agent.resume True --agent.load-run from_retune --agent.load-checkpoint $(basename "$src") --agent.max-iterations $iters 2>&1 | tee $(pwd)/$log"
  sleep 120
  while tmux has-session -t "=train" 2>/dev/null; do sleep 60; done
  if grep -a -q Traceback "$log"; then echo "[$(date +%H:%M)] FAILED: $log"; grep -a -A12 Traceback "$log" | tail -14; LAST="$src"; return 1; fi
  local run_dir ckpt
  run_dir=$(ls -dt logs/rsl_rl/$exp/2*/ | head -1)
  ckpt=$(ls -t "$run_dir"model_*.pt | head -1)
  mkdir -p "$dest"; cp "$ckpt" "$dest/"; cp "$run_dir"*.onnx "$dest/" 2>/dev/null; cp -r "$run_dir"params "$dest/" 2>/dev/null; cp "$log" "$dest/train.log"
  echo "$what From $src. Source $run_dir $(basename "$ckpt"). Saved $(date)." > "$dest/README.txt"
  echo "[$(date +%H:%M)] saved to $dest"
  LAST="$dest/$(basename "$ckpt")"
}
run Mjlab-KickPower-Flat-Booster-K1 k1_kick_power policies/k1_kick_v7_head/model_36995.pt policies/k1_kick_v8_head2 train_k1_kick_head2.log 1000 "$P" "K1 kick (ground), stronger head speed limit."
KICK="$LAST"
for sp in "2.0 4.5" "4.5 7.0"; do
  uv run python scripts/dribbling/check_head_speed.py Mjlab-KickPower-Flat-Booster-K1 "$KICK" $sp 2>&1 | grep -a "^RESULT"
  uv run python scripts/dribbling/check_kick_accuracy.py "$KICK" $sp 2>&1 | grep -a -E "^Kicked|kick angle|speed ratio mean" | grep -a -v "^|"
done
env $P uv run python scripts/dribbling/check_stride_kick.py "$KICK" 2>&1 | grep -a -E "RESULT (bank|standing)"

run Mjlab-FirstTouch-Flat-Booster-K1 k1_first_touch policies/k1_first_touch_v2/model_23495.pt policies/k1_first_touch_v3 train_k1_first_touch3.log 2500 "" "K1 directional first touch, tighter direction reward."
TOUCH="$LAST"
uv run python scripts/dribbling/check_first_touch.py Mjlab-FirstTouch-Flat-Booster-K1 "$TOUCH" 2>&1 | grep -a "^RESULT"
echo "== first touch -> dribble"
uv run python scripts/dribbling/check_handover_touch_dribble.py "$TOUCH" policies/k1_dribble_v8_contact/model_27496.pt 2>&1 | grep -a "^RESULT"
echo "== walk -> first touch"
uv run python scripts/dribbling/check_handover_walk_skill.py Mjlab-FirstTouch-Flat-Booster-K1 "$TOUCH" 0.5 1.2 2>&1 | grep -a "^RESULT"
echo "== receive -> dribble -> shoot (ground kick)"
uv run python scripts/dribbling/demo_receive_dribble_shoot.py policies/k1_receive_walk_v3_contact/model_17996.pt policies/k1_dribble_v8_contact/model_27496.pt "$KICK" --headless 40 2>&1 | grep -a "^RESULT"
echo "[$(date +%H:%M)] done"
