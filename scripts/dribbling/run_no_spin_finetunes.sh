#!/usr/bin/env bash
# Fine-tune the first-time pass, the kick and the air shot with turning
# counted in the stand-still reward and a mild spin penalty at the strike.
set -uo pipefail
cd "$(dirname "$0")/../.."
run() {  # task exp src dest log iters envs description
  local task=$1 exp=$2 src=$3 dest=$4 log=$5 iters=$6 envs=$7 what=$8
  rm -rf "logs/rsl_rl/$exp/from_nospin"; mkdir -p "logs/rsl_rl/$exp/from_nospin"; cp "$src" "logs/rsl_rl/$exp/from_nospin/"
  echo "[$(date +%H:%M)] starting: $what (from $src)"
  tmux new-session -d -s train "cd $(pwd) && $envs uv run train $task --env.scene.num-envs 8192 --agent.resume True --agent.load-run from_nospin --agent.load-checkpoint $(basename "$src") --agent.max-iterations $iters 2>&1 | tee $(pwd)/$log"
  sleep 120
  while tmux has-session -t "=train" 2>/dev/null; do sleep 60; done
  if grep -a -q Traceback "$log"; then echo "[$(date +%H:%M)] FAILED: $log"; grep -a -A12 Traceback "$log" | tail -14; LAST=""; return 1; fi
  local run_dir ckpt
  run_dir=$(ls -dt logs/rsl_rl/$exp/2*/ | head -1)
  ckpt=$(ls -t "$run_dir"model_*.pt | head -1)
  mkdir -p "$dest"; cp "$ckpt" "$dest/"; cp "$run_dir"*.onnx "$dest/" 2>/dev/null; cp -r "$run_dir"params "$dest/" 2>/dev/null; cp "$log" "$dest/train.log"
  echo "$what Turning counted in the stand-still reward after the strike, mild spin penalty at the strike. From $src. Source $run_dir $(basename "$ckpt"). Saved $(date)." > "$dest/README.txt"
  echo "[$(date +%H:%M)] saved to $dest"
  LAST="$dest/$(basename "$ckpt")"
}
P="MJLAB_K1_POWER_SPEED=4.5,7.0"
run Mjlab-FirstTouchPass-Flat-Booster-K1 k1_first_touch_pass policies/k1_first_touch_pass_v2/model_26994.pt policies/k1_first_touch_pass_v3 train_k1_first_touch_pass3.log 1500 "" "K1 first-time pass, less body turning."
if [ -n "$LAST" ]; then
  uv run python scripts/dribbling/check_turn_after.py Mjlab-FirstTouchPass-Flat-Booster-K1 "$LAST" 2>&1 | grep -a "^RESULT"
  uv run python scripts/dribbling/check_first_touch.py Mjlab-FirstTouchPass-Flat-Booster-K1 "$LAST" 2>&1 | grep -a "^RESULT"
fi
run Mjlab-KickPower-Flat-Booster-K1 k1_kick_power policies/k1_kick_v5_contact/model_33997.pt policies/k1_kick_v6_nospin train_k1_kick_nospin.log 1500 "$P" "K1 kick (ground), less body turning."
if [ -n "$LAST" ]; then
  uv run python scripts/dribbling/check_turn_after.py Mjlab-KickPower-Flat-Booster-K1 "$LAST" 2>&1 | grep -a "^RESULT"
  for sp in "2.0 4.5" "4.5 7.0"; do uv run python scripts/dribbling/check_kick_accuracy.py "$LAST" $sp 2>&1 | grep -a -E "^Kicked|kick angle|speed ratio mean" | grep -a -v "^|"; done
  env $P uv run python scripts/dribbling/check_stride_kick.py "$LAST" 2>&1 | grep -a -E "RESULT (bank|standing)"
fi
run Mjlab-KickAir-Flat-Booster-K1 k1_kick_air policies/k1_kick_air_v2/model_36996.pt policies/k1_kick_air_v3_nospin train_k1_kick_air_nospin.log 1500 "$P" "K1 air shot, less body turning."
if [ -n "$LAST" ]; then
  uv run python scripts/dribbling/check_turn_after.py Mjlab-KickAir-Flat-Booster-K1 "$LAST" 2>&1 | grep -a "^RESULT"
  for sp in "2.0 4.5" "4.5 7.0"; do
    uv run python scripts/dribbling/check_kick_accuracy.py "$LAST" $sp 2>&1 | grep -a -E "^Kicked|kick angle|speed ratio mean" | grep -a -v "^|"
    uv run python scripts/dribbling/check_kick_loft.py "$LAST" $sp 2>&1 | grep -a "^RESULT cmd"
  done
fi
echo "[$(date +%H:%M)] done"
