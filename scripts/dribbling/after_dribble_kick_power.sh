#!/usr/bin/env bash
# After the dribble fine-tunes: fine-tune the stride kick for forward power
# shots with the motor torque-speed curves on, save it and measure it.
set -uo pipefail
cd "$(dirname "$0")/../.."
echo "[$(date +%H:%M)] waiting for the dribble fine-tunes to finish"
while tmux has-session -t "=chain8" 2>/dev/null; do sleep 60; done
src=$(ls -t policies/k1_kick_stride_v1/model_*.pt | head -1)
rm -rf logs/rsl_rl/k1_kick_power/from_stride
mkdir -p logs/rsl_rl/k1_kick_power/from_stride
cp "$src" logs/rsl_rl/k1_kick_power/from_stride/
echo "[$(date +%H:%M)] starting the power-kick fine-tune from $src"
tmux new-session -d -s kick "cd $(pwd) && uv run train Mjlab-KickPower-Flat-Booster-K1 --env.scene.num-envs 8192 --agent.resume True --agent.load-run from_stride --agent.load-checkpoint $(basename "$src") --agent.max-iterations 4000 2>&1 | tee $(pwd)/train_k1_kick_power.log"
sleep 120
while tmux has-session -t "=kick" 2>/dev/null; do sleep 60; done
run_dir=$(ls -dt logs/rsl_rl/k1_kick_power/2*/ | head -1)
ckpt=$(ls -t "$run_dir"model_*.pt | head -1)
dest=policies/k1_kick_power_v1
mkdir -p "$dest"
cp "$ckpt" "$dest/"; cp "$run_dir"*.onnx "$dest/" 2>/dev/null; cp -r "$run_dir"params "$dest/" 2>/dev/null; cp train_k1_kick_power.log "$dest/train.log"
echo "K1 kick: k1_kick_stride_v1 fine-tuned with forward power shots (half the kicks within +-45 deg at 5-8 m/s, toe allowed above 4.5 m/s) and motor torque-speed curves on. Keeps the dribble hand-over. Source $run_dir $(basename "$ckpt"). Saved $(date)." > "$dest/README.txt"
echo "[$(date +%H:%M)] saved to $dest"
for sp in "2.0 3.5" "3.5 5.0" "5.0 6.5" "6.5 8.0"; do
  echo "== speeds $sp (stride kick, then power kick)"
  for c in "$src" "$dest/$(basename "$ckpt")"; do
    uv run python scripts/dribbling/check_kick_accuracy.py "$c" $sp 2>&1 | grep -a -E "^Kicked|inside-of|kick angle|speed ratio mean|Traceback" | grep -a -v "^|"
  done
done
uv run python scripts/dribbling/check_stride_kick.py "$dest/$(basename "$ckpt")" 2>&1 | grep -a -E "RESULT (bank|standing)"
echo "[$(date +%H:%M)] done"
