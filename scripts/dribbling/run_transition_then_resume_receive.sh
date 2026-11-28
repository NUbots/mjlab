#!/usr/bin/env bash
# Pause receive training at its next checkpoint, train the dribble-to-kick
# transition, then resume receive training where it stopped. Meant to run in
# its own tmux session. Usage: run_transition_then_resume_receive.sh <N>
# where model_<N>.pt is the receive checkpoint to pause at.
set -uo pipefail
cd "$(dirname "$0")/../.."
pause_at=$1
receive_dir=$(ls -dt logs/rsl_rl/k1_receive/*/ | head -1)
dribble=$(ls -t policies/k1_dribble_v4_feet_only/model_*.pt | head -1)
kick=$(ls -t policies/k1_kick_v3_quiet_arms/model_*.pt | head -1)

echo "[$(date +%H:%M)] waiting for receive checkpoint model_${pause_at}.pt"
until [ -f "${receive_dir}model_${pause_at}.pt" ]; do sleep 20; done
sleep 5
tmux kill-session -t "=receive"
mv train_k1_receive.log "train_k1_receive_run3_to_${pause_at}.log"
echo "[$(date +%H:%M)] receive paused at iteration $pause_at"

echo "[$(date +%H:%M)] collecting the state bank from $dribble"
uv run python scripts/dribbling/collect_state_bank.py "$dribble" 2>&1 | grep -a -E "^Saved|^robot speed|Traceback|Error"

rm -rf logs/rsl_rl/k1_kick_stride/from_kick
mkdir -p logs/rsl_rl/k1_kick_stride/from_kick
cp "$kick" logs/rsl_rl/k1_kick_stride/from_kick/
echo "[$(date +%H:%M)] starting the stride-kick fine-tune from $kick"
tmux new-session -d -s stride "cd $(pwd) && uv run train Mjlab-KickStride-Flat-Booster-K1 --env.scene.num-envs 8192 --agent.resume True --agent.load-run from_kick --agent.load-checkpoint $(basename "$kick") --agent.max-iterations 4000 2>&1 | tee $(pwd)/train_k1_kick_stride.log"
sleep 120
while tmux has-session -t "=stride" 2>/dev/null; do sleep 60; done

run_dir=$(ls -dt logs/rsl_rl/k1_kick_stride/2*/ | head -1)
ckpt=$(ls -t "$run_dir"model_*.pt | head -1)
dest=policies/k1_kick_stride_v1
mkdir -p "$dest"
cp "$ckpt" "$dest/"
cp "$run_dir"*.onnx "$dest/" 2>/dev/null
cp -r "$run_dir"params "$dest/" 2>/dev/null
cp train_k1_kick_stride.log "$dest/train.log"
echo "Kick out of a dribble (Mjlab-KickStride-Flat-Booster-K1): k1_kick_v3_quiet_arms fine-tuned from mid-dribble states of k1_dribble_v4_feet_only (75% of episodes) and standing starts (25%). Source $run_dir $(basename "$ckpt"). Saved $(date)." > "$dest/README.txt"
echo "[$(date +%H:%M)] stride kick saved to $dest ($(grep -a 'Learning iteration' train_k1_kick_stride.log | tail -1 | grep -o '[0-9]*/[0-9]*'))"

remaining=$((12000 - pause_at))
echo "[$(date +%H:%M)] resuming receive training for $remaining iterations"
tmux new-session -d -s receive "cd $(pwd) && uv run train Mjlab-Receive-Flat-Booster-K1 --env.scene.num-envs 8192 --agent.resume True --agent.load-run $(basename "$receive_dir") --agent.load-checkpoint model_${pause_at}.pt --agent.max-iterations $remaining 2>&1 | tee $(pwd)/train_k1_receive.log"
echo "[$(date +%H:%M)] receive training resumed in tmux session 'receive'"
