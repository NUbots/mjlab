# K1 ball skills fine-tuned on the first robot data (2026-12-08)

The six skills NUbots runs, each fine-tuned on what the first real-robot recordings with motor commands
(2026-12-04: the hanging motor sys-ID run and the walk part of the keyboardskills session) showed about the
robot. Every number below is from mjlab under the robot conditions (robot camera timing + fitted motors); none of
these policies has been run in NUSim or on the robot yet.

## What the robot data showed

**Gains.** Keep sending the current gains (kp 80 / 50 / 10 / 4). Fitting the hanging robot's joint motion, the motors
deliver the gains that are sent: holding the leg gains at 0.55x fits 5-30x worse than 1x on hip pitch, hip roll and
knee. The Booster torque estimate (`tau_est`) reads about 0.55x the real torque, which is what made the gains look
low before. The ankles, hip yaw and arms are too light to tell the absolute stiffness hanging; 1x fits them as well.

**Motor model.** With kp fixed at 1x, the fit gives (now `MJLAB_K1_MOTOR=sysid` in mjlab):

| joint group | damping vs model | rotor inertia (kg m^2) | friction (N m) |
| --- | --- | --- | --- |
| hip pitch | 1.25x | 0.092 (model 0.048) | 0.18 |
| hip roll | 1.15x | 0.080 (model 0.034) | 0.46 |
| hip yaw | 1.09x | 0.054 (model 0.028) | 0.38 |
| knee | 1.06x | 0.091 (model 0.096) | 0.56 |
| ankle pitch | 1.30x | 0.029 | 0.56 |
| ankle roll | 0.15x (rings at ~10 Hz) | 0.009 | 0.18 |
| shoulder | 0.92x | 0.013 | 0.21 |
| head | 0.54x | 0.0067 | 0.17 |

Extra delay 0-10 ms on the legs. Replaying the robot's walk commands through the same walk policy in mjlab and
comparing gait metrics (mismatch in units of the robot's own run-to-run spread): default motors 0.48, fitted damping
and inertia with 0-40 ms delay 0.41. Adding the fitted friction made it worse (0.47-0.56), so friction is left out
(`MJLAB_K1_MOTOR=sysid_friction` to try it). Soft legs (0.55x) give 1.93 and 70% of sim robots fall.

**Camera timing.** On the robot Yolo's ball arrives 146 / 162 / 180 ms (5th / 50th / 95th percentile) after the
image, against 43-88 ms in NUSim, with images every 33 or 67 ms. That is PAM v5 (PAM v4's NUSim error model with
the robot timing). Under it the deployed dribble v22 dropped from 97 / 93% to 48-67 / 24-39% of figure-of-eight
circles (0.8 / 0.5 m), which is why everything was fine-tuned. The recordings had no ball, so Yolo's accuracy on the
robot is still unmeasured (needs the ball session).

Also seen: the Booster walk does not step for turn +-0.6 or side +-0.2 (same in mjlab), and `BoosterOdometry` is
all zero.

## The new policies

Each folder has the checkpoint, its ONNX export, the training params and a README. All trained from the deployed
checkpoint with PAM v5, `MJLAB_K1_MOTOR=sysid`, NUbots' joint-target clamp and ball contact randomization, plus
that skill's own recipe.

| skill | folder | from | result vs deployed (robot conditions) | falls |
| --- | --- | --- | --- | --- |
| dribble | `k1_dribble_v26_robot/model_36100` | v22 35100, 1500 it | fig-8 0.8 / 0.5 m: 48-67 / 24-39% -> **90 / 80%** | 0% |
| receive | `k1_receive_walk_v10_robot/model_20799` | v8 20000, 800 it | trapped (walking / standing starts, 8192 passes): 78 / 83% -> **81 / 84%** | 0% |
| ground kick | `k1_kick_v13_robot/model_41700` | v12 41292, 800 it | within 5 deg (2-4.5 / 4.5-7 m/s): 92 / 89% -> **95 / 94%**; fast speed 0.86x -> 1.01x; struck from hand-over 93 -> 97% | 0% |
| air shot | `k1_kick_air_v9_robot/model_44890` | v8 44091, 800 it | within 5 deg: 96 / 98% -> **99 / 98%**; struck from hand-over 95 -> 99% | 0% |
| first-time pass | `k1_first_touch_pass_v9_robot/model_35888` | v8 35089, 800 it | within 20 deg 0.3 s after the touch: 66 -> **73%**; shin/knee touches 24 -> 11% | 0% |
| first touch | `k1_first_touch_v7_robot/model_28200` | v6 27798, 800 it | within 20 deg: 50 -> **55%**; ball within 1 m after 1.5 s: 85 -> 91%; shin/knee 18 -> 11% | 0% |

`k1_receive_walk_v11_robot/model_22200` is v10 trained 1500 iterations more: 81 / 86%, tied with v10 within noise.

Things to know before running them:
- Slow ground kicks now come out ~15% faster than commanded, slow air shots ~9% (and a little higher, 0.33 m peak
  mean). Ask for a little less on gentle passes.
- All six have the same inputs (234), outputs (22 joints) and joint order as the versions they replace, and their
  ONNX metadata carries the same gains to send (kp 80 / 50 / 10 / 4, kd 4 / 2 / 1 / 0.25): the fitted damping and
  rotor inertia are how the motors respond to those gains, not new gains. They drop in where the current ONNX
  files are.

## Receive: where it still fails

v10 on 8192 medium passes (1.5-3 m, up to 2.5 m/s): 82.5% trapped. Of the rest, 6.4% are stopped in front of the
robot without an inside-of-foot touch (not counted by the test, but the robot has the ball), 6.9% bounce loose or
away, 2.8% are never touched, 0.1% fall. A shin or knee touch is in 28% of failures. Short passes (under 2 m) are
the worst (76%). On the full training set (up to 8 m and 3.5 m/s) it traps 65%: passes 0.5-1 m wide of the robot
49%, 3-4 m/s 54%, fast passes from under 2 m 34%.

The biggest gains on the NUbots side: line the robot up in the path of the pass before it arrives (passes aimed
within 10 cm are trapped 74-86%), and cut the camera latency. On the training side: sample the passes it fails
more often and penalize the ball bouncing off.

## Logs

In the mjlab working tree (not committed): `test_robot_finetunes.log`, `test_k1_dribble_v26.log`,
`recheck_dribble_v26.log`, `test_k1_receive_v10.log`, `test_k1_receive_v11.log`, `test_k1_receive_big.log`,
`test_k1_receive_failures.log`, `test_k1_kicks_robot.log`, `check_robot_models.log`, `compare_walk_motors.log`.
