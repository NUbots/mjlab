#!/usr/bin/env bash
# After the kick run and the dribble fine-tune (see
# after_kick_finetune_dribble.sh): if the fine-tuned dribble still dribbles,
# save it, record a bank of mid-dribble states from it, and fine-tune the kick
# from those states (the dribble-to-kick transition). Meant to run in its own
# tmux session.
set -uo pipefail
cd "$(dirname "$0")/../.."
log=train_k1_dribble_finetune.log

echo "[$(date +%H:%M)] waiting for the kick run and the dribble fine-tune"
while tmux has-session -t "=chain" 2>/dev/null; do sleep 60; done
while tmux has-session -t "=dribble" 2>/dev/null; do sleep 60; done

metric() { grep -a "$1" "$log" | tail -50 | awk '{s+=$NF} END {if (NR) printf "%.3f", s/NR; else print "nan"}'; }
ball_speed=$(metric "Metrics/ball_speed_along_cmd_mean")
ep_len=$(metric "Mean episode length")
arms=$(metric "Episode_Reward/arm_posture")
last_iter=$(grep -a "Learning iteration" "$log" | tail -1 | grep -o "[0-9]*/[0-9]*")
echo "[$(date +%H:%M)] fine-tune ended at $last_iter: ball speed along command $ball_speed m/s, episode length $ep_len, arm penalty $arms"

run_dir=$(ls -dt logs/rsl_rl/k1_dribble/*/ | head -1)
ckpt=$(ls -t "$run_dir"model_*.pt | head -1)
dest=policies/k1_dribble_v3_arms_nusim_ball
mkdir -p "$dest"
cp "$ckpt" "$dest/"
cp "$run_dir"*.onnx "$dest/" 2>/dev/null
cp -r "$run_dir"params "$dest/" 2>/dev/null
cp "$log" "$dest/train.log"
{
  echo "Booster K1 dribbling policy, fine-tuned from k1_dribble_v2_symmetric with an arm-posture penalty on the NUSim ball (78.5 mm, 290 g)."
  echo "Saved: $(date)"
  echo "Source run: $run_dir, checkpoint $(basename "$ckpt"), last iteration $last_iter"
  echo "Last-50-iteration means: ball speed along command $ball_speed m/s, episode length $ep_len steps, arm penalty $arms"
  echo "Play: uv run play Mjlab-Dribble-Flat-Booster-K1 --checkpoint-file $dest/$(basename "$ckpt") --viewer native"
} > "$dest/README.txt"
echo "[$(date +%H:%M)] dribble policy saved to $dest"

# Gate: the v2 policy ran at about 0.7 m/s and 830 steps. Do not build the
# transition on a dribble the fine-tune has broken.
if ! awk -v b="$ball_speed" -v e="$ep_len" 'BEGIN {exit !(b >= 0.55 && e >= 700)}'; then
  echo "[$(date +%H:%M)] STOP: fine-tuned dribble is below the gate (0.55 m/s, 700 steps); not starting the transition"
  exit 1
fi

echo "[$(date +%H:%M)] collecting the state bank"
uv run python scripts/dribbling/collect_state_bank.py "$ckpt" 2>&1 | grep -a -E "^Saved|^robot speed|Traceback|Error"
if [ ! -f policies/state_banks/k1_dribble_bank.pt ]; then
  echo "[$(date +%H:%M)] STOP: no state bank written"
  exit 1
fi

kick_ckpt=$(ls -t policies/k1_kick_v2_inside_foot/model_*.pt | head -1)
mkdir -p logs/rsl_rl/k1_kick_stride/from_kick
cp "$kick_ckpt" logs/rsl_rl/k1_kick_stride/from_kick/
echo "[$(date +%H:%M)] starting the stride-kick fine-tune from $kick_ckpt"
tmux new-session -d -s stride "cd $(pwd) && uv run train Mjlab-KickStride-Flat-Booster-K1 --env.scene.num-envs 8192 --agent.resume True --agent.load-run from_kick --agent.load-checkpoint $(basename "$kick_ckpt") --agent.max-iterations 4000 2>&1 | tee $(pwd)/train_k1_kick_stride.log"
echo "[$(date +%H:%M)] stride-kick fine-tune launched in tmux session 'stride'"
