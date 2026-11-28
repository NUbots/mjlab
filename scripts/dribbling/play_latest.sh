#!/usr/bin/env bash
# Open a viewer on the newest checkpoint of a skill: dribble (default), kick,
# stride (the kick out of a dribble) or receive.
# Extra args go to `play` (e.g. --viewer viser, --num-envs 9).
set -euo pipefail
cd "$(dirname "$0")/../.."
skill="dribble"
if [[ "${1:-}" == "dribble" || "${1:-}" == "kick" || "${1:-}" == "stride" || "${1:-}" == "receive" ]]; then skill="$1"; shift; fi
case "$skill" in
  kick) task="Mjlab-Kick-Flat-Booster-K1"; exp="k1_kick" ;;
  stride) task="Mjlab-KickStride-Flat-Booster-K1"; exp="k1_kick_stride" ;;
  receive) task="Mjlab-Receive-Flat-Booster-K1"; exp="k1_receive" ;;
  *) task="Mjlab-Dribble-Flat-Booster-K1"; exp="k1_dribble" ;;
esac
ckpt=$(ls -t logs/rsl_rl/${exp}/*/model_*.pt | head -1)
echo "Playing $ckpt"
exec uv run play "$task" --checkpoint-file "$ckpt" --viewer native --num-envs 4 "$@"
