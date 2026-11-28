#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/../.."
echo "[$(date +%H:%M)] starting the no-pinch kick fine-tune"
tmux new-session -d -s kick "cd $(pwd) && MJLAB_K1_POWER_SPEED=5.0,8.0 uv run train Mjlab-KickPower-Flat-Booster-K1 --env.scene.num-envs 8192 --agent.resume True --agent.load-run from_backup --agent.load-checkpoint model_27500.pt --agent.max-iterations 3000 2>&1 | tee $(pwd)/train_k1_kick_nopinch2.log"
sleep 120
while tmux has-session -t "=kick" 2>/dev/null; do sleep 60; done
run_dir=$(ls -dt logs/rsl_rl/k1_kick_power/2*/ | head -1)
ckpt=$(ls -t "$run_dir"model_*.pt | head -1)
dest=policies/k1_kick_power_v3_no_pinch
mkdir -p "$dest"
cp "$ckpt" "$dest/"; cp "$run_dir"*.onnx "$dest/" 2>/dev/null; cp -r "$run_dir"params "$dest/" 2>/dev/null; cp train_k1_kick_nopinch2.log "$dest/train.log"
echo "K1 kick for match use: k1_kick_power_v2_dribble_v6 (via backup iteration 27500) fine-tuned with a penalty on squeezing the ball into the ground (measured every physics substep), power shots 5-8 m/s within +-45 deg, passes 2-5 m/s within +-135 deg, ball kept low, from v6 dribble states (75%) and standing (25%), torque-speed curves on. Source $run_dir $(basename "$ckpt"). Saved $(date)." > "$dest/README.txt"
echo "[$(date +%H:%M)] saved to $dest"
for sp in "2.0 3.5" "3.5 5.0" "5.0 6.5" "6.5 8.0"; do
  echo "== speeds $sp"
  uv run python scripts/dribbling/check_kick_accuracy.py "$dest/$(basename "$ckpt")" $sp 2>&1 | grep -a -E "^Kicked|inside-of|kick angle|speed ratio mean|Traceback" | grep -a -v "^|"
  uv run python scripts/dribbling/check_kick_pinch.py "$dest/$(basename "$ckpt")" $sp 2>&1 | grep -a -E "^RESULT|Traceback"
done
MJLAB_K1_POWER_SPEED=5.0,8.0 uv run python scripts/dribbling/check_stride_kick.py "$dest/$(basename "$ckpt")" 2>&1 | grep -a -E "RESULT (bank|standing)"
rx=$(ls -t policies/k1_receive_walk_v1/model_*.pt | head -1)
uv run python scripts/dribbling/demo_receive_dribble_shoot.py "$rx" policies/k1_dribble_v6_curves/model_25997.pt "$dest/$(basename "$ckpt")" --headless 20 2>&1 | grep -a -E "^RESULT|Traceback"
echo "[$(date +%H:%M)] done"
