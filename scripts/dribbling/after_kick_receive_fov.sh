#!/usr/bin/env bash
# After the kick run: short fine-tune of the receive-on-the-move policy with
# passes limited to +-40 deg (5 deg inside the camera's field of view).
set -uo pipefail
cd "$(dirname "$0")/../.."
echo "[$(date +%H:%M)] waiting for the kick run (chain11) to finish"
while tmux has-session -t "=chain11" 2>/dev/null; do sleep 60; done
src=policies/k1_receive_walk_v1/model_14998.pt
rm -rf logs/rsl_rl/k1_receive_walk/from_v1; mkdir -p logs/rsl_rl/k1_receive_walk/from_v1; cp "$src" logs/rsl_rl/k1_receive_walk/from_v1/
echo "[$(date +%H:%M)] starting the +-40 deg receive fine-tune"
tmux new-session -d -s receive "cd $(pwd) && uv run train Mjlab-ReceiveWalk-Flat-Booster-K1 --env.scene.num-envs 8192 --agent.resume True --agent.load-run from_v1 --agent.load-checkpoint model_14998.pt --agent.max-iterations 1500 2>&1 | tee $(pwd)/train_k1_receive_fov.log"
sleep 120
while tmux has-session -t "=receive" 2>/dev/null; do sleep 60; done
run_dir=$(ls -dt logs/rsl_rl/k1_receive_walk/2*/ | head -1)
ckpt=$(ls -t "$run_dir"model_*.pt | head -1)
dest=policies/k1_receive_walk_v2_fov40
mkdir -p "$dest"; cp "$ckpt" "$dest/"; cp "$run_dir"*.onnx "$dest/" 2>/dev/null; cp -r "$run_dir"params "$dest/" 2>/dev/null; cp train_k1_receive_fov.log "$dest/train.log"
echo "K1 receive (standing or walking): k1_receive_walk_v1 fine-tuned with passes limited to +-40 deg of the heading (5 deg inside the camera's 90 deg field of view), torque-speed curves on. Source $run_dir $(basename "$ckpt"). Saved $(date)." > "$dest/README.txt"
echo "[$(date +%H:%M)] saved to $dest"
for b in "0 20" "20 40"; do set -- $b
  for c in "$src" "$dest/$(basename "$ckpt")"; do uv run python scripts/dribbling/check_receive_bearing.py "$c" $1 $2 2>&1 | grep -a "RESULT\|Traceback"; done
done
uv run python scripts/dribbling/check_receive_walk.py "$dest/$(basename "$ckpt")" 2>&1 | grep -a "RESULT"
echo "[$(date +%H:%M)] done"
