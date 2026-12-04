#!/bin/bash
# NUbots purpose::MotorSysId in NUSim, the robot hanging, then the fit:
#
#   [FIELD=rope|hang] scripts/dribbling/sysid/nusim_sysid.sh <tag> [ideal|motor]
#
# Needs a hanging field in ~/NUSim_main (local, not committed): `rope` (default,
# models/k1/k1_scene_rope.xml: dangling from one 0.8 m rope tied to a handle on the top of the
# back, free to swing, tilt and spin, like the lab) or `hang` (k1_scene_hang.xml: torso welded
# in the air). And the nusim-motorsysid role configured in ~/NUbots_dribble (USER=sebdribble).
# `motor` turns on NUSim's motor model (10-40 ms delay, torque-speed curve). STATE_DIV: physics
# steps per LowState (2 = 500 Hz, the real K1's rate). FIT_ARGS: extra fit_motor_sysid.py
# arguments. Output: ~/NUbots_dribble/recordings/motorsysid/<time>/ and its fit.json; logs in
# ~/nusim_sysid_test.
set -u
TAG=$1 MOTOR=${2:-ideal} FIELD=${FIELD:-rope}
OUT=~/nusim_sysid_test
SIMCFG=~/NUSim_main/mujoco/config/simulation.yaml
LOCO=~/NUSim_main/mujoco/config/locomotion.yaml
mkdir -p $OUT
if docker ps --format '{{.Image}}' | grep -q '^k1sim'; then echo 'another NUSim is running; stop it first'; exit 1; fi
grep -q "^  $FIELD:" $SIMCFG || { echo "NUSim has no $FIELD field (see the comment at the top)"; exit 1; }
export USER=sebdribble LOGNAME=sebdribble
cp $SIMCFG $OUT/simulation.yaml.before
cp $LOCO $OUT/locomotion.yaml.before
sed -i "s/^state_publish_divisor: [0-9]*/state_publish_divisor: ${STATE_DIV:-2}/" $SIMCFG
[ "$MOTOR" = motor ] && sed -i '/^motor_model:/,$ s/^  enabled: .*/  enabled: true/' $LOCO
(cd ~/NUbots_dribble && ./b build > "$OUT/${TAG}_build.log" 2>&1) || { echo build failed; cp $OUT/simulation.yaml.before $SIMCFG; cp $OUT/locomotion.yaml.before $LOCO; exit 1; }
BEFORE=$(docker ps -q --no-trunc | sort)
(cd ~/NUSim_main && script -qfec "./b run sim/soccer --headless --field $FIELD" "$OUT/${TAG}_nusim.log" > /dev/null 2>&1 < /dev/null &)
sleep 15
(cd ~/NUbots_dribble && script -qfec "./b run nusim/motorsysid" "$OUT/${TAG}_nubots.log" > /dev/null 2>&1 < /dev/null &)
for i in $(seq 1 ${WAIT_TICKS:-360}); do
  sleep 5
  grep -aq -E "Finished: holding|not moving|Shutting down mid-run" "$OUT/${TAG}_nubots.log" 2>/dev/null && break
done
sleep 6
# Stop only the containers this script started
comm -13 <(echo "$BEFORE") <(docker ps -q --no-trunc | sort) | xargs -r docker kill > /dev/null
cp $OUT/simulation.yaml.before $SIMCFG
cp $OUT/locomotion.yaml.before $LOCO
RUN=$(ls -d ~/NUbots_dribble/recordings/motorsysid/2*T*/ | tail -1)
echo "run: $RUN"
cd ~/mjlab && uv run --with numba python scripts/dribbling/sysid/fit_motor_sysid.py "$RUN" ${FIT_ARGS:-}
