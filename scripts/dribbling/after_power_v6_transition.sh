#!/usr/bin/env bash
# After the power-kick run: find its speed ceiling, raise the power bar if it
# has reached the current one, record mid-dribble states from the approved
# curved dribble (v6), and fine-tune the power kick from those states.
set -uo pipefail
cd "$(dirname "$0")/../.."
echo "[$(date +%H:%M)] waiting for the power-kick run (chain9) to finish"
while tmux has-session -t "=chain9" 2>/dev/null; do sleep 60; done
power=$(ls -t policies/k1_kick_power_v1/model_*.pt | head -1)

echo "[$(date +%H:%M)] speed ceiling of $power"
ratio=nan
for sp in "6.5 8.0" "8.0 10.0"; do
  out=$(uv run python scripts/dribbling/check_kick_accuracy.py "$power" $sp 2>&1 | grep -a -E "^Kicked|kick angle   0|speed ratio mean|Traceback")
  echo "== speeds $sp"; echo "$out"
  [ "$sp" = "6.5 8.0" ] && ratio=$(echo "$out" | grep -o "speed ratio mean [0-9.]*" | awk '{print $4}')
done
if awk -v r="$ratio" 'BEGIN {exit !(r >= 0.95)}'; then
  bar="6.0,10.0"; echo "[$(date +%H:%M)] reaches 7.25 m/s commands (ratio $ratio): raising the power bar to 6-10 m/s"
else
  bar="5.0,8.0"; echo "[$(date +%H:%M)] ratio $ratio at 6.5-8 m/s: keeping the power bar at 5-8 m/s"
fi

echo "[$(date +%H:%M)] recording mid-dribble states from the curved dribble (v6)"
uv run python scripts/dribbling/collect_state_bank.py policies/k1_dribble_v6_curves/model_25997.pt 2>&1 | grep -a -E "^Saved|^robot speed|Traceback"

src_dir=$(ls -dt logs/rsl_rl/k1_kick_power/2*/ | head -1)
rm -rf logs/rsl_rl/k1_kick_power/from_power_v1
mkdir -p logs/rsl_rl/k1_kick_power/from_power_v1
cp "$power" logs/rsl_rl/k1_kick_power/from_power_v1/
echo "[$(date +%H:%M)] starting the transition + power fine-tune (bar $bar)"
tmux new-session -d -s kick "cd $(pwd) && MJLAB_K1_POWER_SPEED=$bar uv run train Mjlab-KickPower-Flat-Booster-K1 --env.scene.num-envs 8192 --agent.resume True --agent.load-run from_power_v1 --agent.load-checkpoint $(basename "$power") --agent.max-iterations 4000 2>&1 | tee $(pwd)/train_k1_kick_power2.log"
sleep 120
while tmux has-session -t "=kick" 2>/dev/null; do sleep 60; done
run_dir=$(ls -dt logs/rsl_rl/k1_kick_power/2*/ | head -1)
ckpt=$(ls -t "$run_dir"model_*.pt | head -1)
dest=policies/k1_kick_power_v2_dribble_v6
mkdir -p "$dest"
cp "$ckpt" "$dest/"; cp "$run_dir"*.onnx "$dest/" 2>/dev/null; cp -r "$run_dir"params "$dest/" 2>/dev/null; cp train_k1_kick_power2.log "$dest/train.log"
echo "K1 kick for match use: k1_kick_power_v1 fine-tuned from mid-dribble states of k1_dribble_v6_curves (75%) and standing (25%), power shots $bar m/s within +-45 deg, passes 2-5 m/s within +-135 deg, ball kept on the ground at all speeds (loft penalty 0.2), motor torque-speed curves on. Source $run_dir $(basename "$ckpt"). Saved $(date)." > "$dest/README.txt"
echo "[$(date +%H:%M)] saved to $dest"
for sp in "2.0 3.5" "3.5 5.0" "5.0 6.5" "6.5 8.0" "8.0 10.0"; do
  echo "== speeds $sp"
  uv run python scripts/dribbling/check_kick_accuracy.py "$dest/$(basename "$ckpt")" $sp 2>&1 | grep -a -E "^Kicked|inside-of|kick angle|speed ratio mean|Traceback" | grep -a -v "^|"
done
MJLAB_K1_POWER_SPEED=$bar uv run python scripts/dribbling/check_stride_kick.py "$dest/$(basename "$ckpt")" 2>&1 | grep -a -E "RESULT (bank|standing)"
rx=$(ls -t policies/k1_receive_walk_v1/model_*.pt | head -1)
uv run python scripts/dribbling/demo_receive_dribble_shoot.py "$rx" policies/k1_dribble_v6_curves/model_25997.pt "$dest/$(basename "$ckpt")" --headless 20 2>&1 | grep -a -E "^RESULT|Traceback"
echo "[$(date +%H:%M)] done"
