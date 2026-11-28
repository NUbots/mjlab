#!/usr/bin/env bash
# After receive training has been resumed and has finished: save the receive
# policy, then fine-tune it from mid-walk states (receive on the move). Meant
# to run in its own tmux session.
set -uo pipefail
cd "$(dirname "$0")/../.."
echo "[$(date +%H:%M)] waiting for receive training to resume and finish"
until grep -q "receive training resumed" chain5.log 2>/dev/null; do sleep 60; done
sleep 120
while tmux has-session -t "=receive" 2>/dev/null; do sleep 60; done

run_dir=$(ls -dt logs/rsl_rl/k1_receive/*/ | head -1)
ckpt=$(ls -t "$run_dir"model_*.pt | head -1)
dest=policies/k1_receive_v1
mkdir -p "$dest"
cp "$ckpt" "$dest/"
cp "$run_dir"*.onnx "$dest/" 2>/dev/null
cp -r "$run_dir"params "$dest/" 2>/dev/null
cp train_k1_receive.log "$dest/train.log"
echo "K1 pass receiving from standing (Mjlab-Receive-Flat-Booster-K1): inside-of-foot first touch, feet only, mirror symmetric, NUSim ball. Source $run_dir $(basename "$ckpt"). Saved $(date)." > "$dest/README.txt"
echo "[$(date +%H:%M)] receive policy saved to $dest ($(grep -a 'Learning iteration' train_k1_receive.log | tail -1 | grep -o '[0-9]*/[0-9]*'))"

rm -rf logs/rsl_rl/k1_receive_walk/from_receive
mkdir -p logs/rsl_rl/k1_receive_walk/from_receive
cp "$ckpt" logs/rsl_rl/k1_receive_walk/from_receive/
echo "[$(date +%H:%M)] starting the receive-from-walking fine-tune"
tmux new-session -d -s rxwalk "cd $(pwd) && uv run train Mjlab-ReceiveWalk-Flat-Booster-K1 --env.scene.num-envs 8192 --agent.resume True --agent.load-run from_receive --agent.load-checkpoint $(basename "$ckpt") --agent.max-iterations 3000 2>&1 | tee $(pwd)/train_k1_receive_walk.log"
sleep 120
while tmux has-session -t "=rxwalk" 2>/dev/null; do sleep 60; done
run_dir=$(ls -dt logs/rsl_rl/k1_receive_walk/2*/ | head -1)
ckpt=$(ls -t "$run_dir"model_*.pt | head -1)
dest=policies/k1_receive_walk_v1
mkdir -p "$dest"
cp "$ckpt" "$dest/"
cp "$run_dir"*.onnx "$dest/" 2>/dev/null
cp -r "$run_dir"params "$dest/" 2>/dev/null
cp train_k1_receive_walk.log "$dest/train.log"
echo "K1 pass receiving on the move (Mjlab-ReceiveWalk-Flat-Booster-K1): k1_receive_v1 fine-tuned from mid-walk states of the booster_mjlab walk policy (75% of episodes) and standing starts (25%). Source $run_dir $(basename "$ckpt"). Saved $(date)." > "$dest/README.txt"
echo "[$(date +%H:%M)] receive-from-walking policy saved to $dest"
