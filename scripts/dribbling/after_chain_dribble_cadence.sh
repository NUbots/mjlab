#!/usr/bin/env bash
# After the receive runs: measure the current dribble on the shrinking figure
# of eight, fine-tune it with the touch-cadence reward (touch the ball at
# least every second step at low speed), then measure the result the same way.
# Meant to run in its own tmux session.
set -uo pipefail
cd "$(dirname "$0")/../.."
echo "[$(date +%H:%M)] waiting for the receive chain to finish"
while tmux has-session -t "=chain6" 2>/dev/null; do sleep 60; done

old=policies/k1_dribble_v4_feet_only/model_19999.pt
echo "[$(date +%H:%M)] figure of eight, current dribble"
uv run python scripts/dribbling/demo_figure8.py "$old" --headless 32 2>&1 | grep -a -E "^RESULT|Traceback" | tee policies/k1_dribble_v4_feet_only/figure8.txt

echo "[$(date +%H:%M)] starting the touch-cadence dribble fine-tune"
tmux new-session -d -s dribble "cd $(pwd) && uv run train Mjlab-Dribble-Flat-Booster-K1 --env.scene.num-envs 8192 --agent.resume True --agent.load-run 2026-11-16_07-36-48 --agent.load-checkpoint model_19999.pt --agent.max-iterations 3000 2>&1 | tee $(pwd)/train_k1_dribble_cadence.log"
sleep 120
while tmux has-session -t "=dribble" 2>/dev/null; do sleep 60; done

run_dir=$(ls -dt logs/rsl_rl/k1_dribble/*/ | head -1)
ckpt=$(ls -t "$run_dir"model_*.pt | head -1)
dest=policies/k1_dribble_v5_close_control
mkdir -p "$dest"
cp "$ckpt" "$dest/"
cp "$run_dir"*.onnx "$dest/" 2>/dev/null
cp -r "$run_dir"params "$dest/" 2>/dev/null
cp train_k1_dribble_cadence.log "$dest/train.log"
echo "K1 dribble, k1_dribble_v4_feet_only fine-tuned with the touch-cadence reward (at low speed, touch the ball at least every second step) and motor torque-speed curves on. Source $run_dir $(basename "$ckpt"). Saved $(date)." > "$dest/README.txt"
echo "[$(date +%H:%M)] dribble saved to $dest ($(grep -a 'Learning iteration' train_k1_dribble_cadence.log | tail -1 | grep -o '[0-9]*/[0-9]*'))"
for it in 20010 21000 22000 22990; do
  echo "== iter $it $(awk -v it="$it" '$0 ~ "Learning iteration "it"/"{f=1} f&&/Learning iteration/&&$0 !~ "iteration "it"/"{f=0} f' train_k1_dribble_cadence.log | grep -a -E "Mean episode length|ball_speed_along_cmd_mean|steps_per_touch|leg_touch|touch_cadence|fell_over" | tr -s ' ' | tr '\n' ';')"
done
uv run python scripts/dribbling/check_dribble_touch.py "$dest/$(basename "$ckpt")" "$old" 2>&1 | grep -a -E "RESULT|touch steps|Traceback"
echo "[$(date +%H:%M)] figure of eight, fine-tuned dribble"
uv run python scripts/dribbling/demo_figure8.py "$dest/$(basename "$ckpt")" --headless 32 2>&1 | grep -a -E "^RESULT|Traceback" | tee "$dest/figure8.txt"
echo "[$(date +%H:%M)] done"
