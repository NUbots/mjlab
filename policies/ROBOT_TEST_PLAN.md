# K1 ball skills on the real robot: what to run and what to log

2026-12-01. This session has two goals:

1. See whether each ball skill works on the real K1.
2. Collect the data that closes the remaining sim-to-real gaps: the motors, and the robot's Yolo.

Nothing has run on hardware since the 2026-11-27 dribble test (v13b, which squatted onto its toes). Since then
every skill has been fine-tuned in mjlab on a model of NUSim's Yolo, with NUbots' joint-target clamp, and tested in
NUSim with the full NUbots stack and real Yolo on rendered images (results below and in each policy's
`README.txt`).

## 1. Setup

### 1.1 NUbots branch and role

- **Branch:** `brooker/dribble-yolo` (GitHub).
- **Role:** `keyboardskills` (`roles/keyboardskills.role`).
  - `skill::Walk` runs the walk and the six ball skills.
  - `purpose::KeyboardSkills` drives them from the keyboard.
  - The ball comes straight from vision, so no localisation is needed.

### 1.2 Turn logging on (the role has none)

`roles/keyboardskills.role` does not run `support::logging::DataLogging`, so nothing is recorded as it stands.

1. Add the module to the role, for example right after `support::SignalCatcher`:

   ```
   support::logging::DataLogging
   ```

2. Add these lines under `messages:` in `module/support/logging/DataLogging/data/config/DataLogging.yaml`:

   ```yaml
   message.booster.BoosterLowCmd: true # joint targets, kp, kd sent to the motors (the most important one)
   message.booster.BoosterModeState: true # Booster mode changes
   message.booster.BoosterFallDownState: true # falls as Booster sees them
   ```

3. These are already on in that file and are needed. Leave them on:

   | Message | Gives |
   | --- | --- |
   | `message.platform.RawSensors` | joint position and velocity, **torque estimate** (`present_current` holds Booster's `tau_est`), **motor temperature**, IMU |
   | `message.input.Sensors` | NUbots' kinematics, which put the camera rays in the world |
   | `message.vision.Balls`, `message.vision.BoundingBoxes` | every Yolo detection the ball skills take |
   | `message.output.CompressedImage` | the camera images, to check detections by eye |
   | `message.nuclear.LogMessage` | skill switches (`Ball skill dribble -> kick`) and key presses |
   | `message.eye.DataPoint`, `message.behaviour.state.WalkState` | walk command and timing |

4. **Check the first recording.** Its `.nbs.idx` must list `message.booster.BoosterLowCmd` and
   `message.nuclear.LogMessage`. The 2026-11-27 recordings had no `LogMessage` although this file enables it, so the
   robot may load a different copy of `DataLogging.yaml` (a per-robot or per-role override). Without `BoosterLowCmd`
   the motor data can't be used: the gains and dynamics fits need the commands next to the motion.

### 1.3 Models

Copy each file below into `module/skill/Walk/data/ball_skills/` under the NUbots name, and update the comments under
`models:` in `module/skill/Walk/data/config/BallSkills.yaml`. Keep the old files to switch back: they are also in
`policies/` here. The walk stays as it is.

| NUbots file | mjlab file | Against what NUbots runs now |
| --- | --- | --- |
| `receive.onnx` | `policies/k1_receive_walk_v8_pam/model_20000.onnx` | NUSim passes trapped 37/40 vs 33/40 |
| `dribble.onnx` | `policies/k1_dribble_v22_pam/model_35100.onnx` | NUSim figure-of-eight circles 13/24 vs 5/24 (v20) |
| `kick.onnx` | `policies/k1_kick_v12_pam/model_41292.onnx` | NUSim within 10° 22/24 vs 13/21; chain goals 34/40 vs 21/40 |
| `kick_air.onnx` | `policies/k1_kick_air_v8_pam/model_44091.onnx` | NUSim 24/24 within 10°, higher shots; chain goals 32/40 vs 20/40 |
| `first_pass.onnx` | `policies/k1_first_touch_pass_v8_pam/model_35089.onnx` | NUSim passed 15/20 vs 11/20, within 20° 12/15 vs 7/11 |
| `first_touch.onnx` | `policies/k1_first_touch_v6_pam/model_27798.onnx` | NUSim redirected 17/20 vs 13/20, within 20° 6/17 vs 4/13, lost on the dribble 3 vs 6. Still the weakest skill |

("Chain" is mjlab's receive → dribble → shot at a goal, 40 attempts.)

### 1.4 Ball size

Set `ball: radius:` in `module/skill/Walk/data/config/BallSkills.yaml` to the ball you use:

| Ball | Radius (m) |
| --- | --- |
| size 3 | 0.0945 |
| size 4 | 0.103 |
| size 5 | 0.1095 |

The default, 0.0785, is NUSim's ball. The skills put each Yolo ray on a sphere of this radius, so a wrong value puts
the ball at the wrong distance.

The policies were trained on the 0.0785 m ball. Receive v8 was checked on sizes 3–5 in mjlab and on size 5 in NUSim,
and works on all of them. The others haven't been tested on bigger balls yet, so **use the smallest ball you have.**

### 1.5 Keys (`purpose::KeyboardSkills`)

| Key | Does |
| --- | --- |
| `1` | Walk |
| `2` | Receive |
| `3` | Dribble, holding the ball still; `w` to go |
| `4` / `5` | Ground kick / air shot |
| `6` / `7` | Directional first touch / first-time pass of the next pass |
| `w` `s` `a` `d` | Walk: velocity steps. Ball skills: ball command steps of 0.2 m/s (robot frame, x forward, y left) |
| `z` `x` | Walk: turn |
| `space` | Zero the command |
| arrows | Head, while walking |
| `q` | Quit |

In `module/purpose/KeyboardSkills/data/config/KeyboardSkills.yaml`, set `start.kick: [2.5, 0.0]` for the first kicks.
The default is a 4 m/s kick.

## 2. Sessions

Make each session its own recording. For each one, write down:

- the start time (robot clock);
- the models loaded;
- the ball size and the surface;
- roughly what was done when.

Film the kicks and passes from the side, with tape marks on the floor every metre. Keep a hand or harness on the robot
the first time each skill runs.

They are in order of risk, lowest first.

| # | What | Time | Gives |
| --- | --- | --- | --- |
| A | Robot hanging, feet clear of the ground (see A below) | 5–10 min | Real gains, command delay and torque per joint: the motor model in both sims |
| B | Robot standing still, ball at measured spots | 10 min | Real Yolo accuracy, range and delay: a perception model for the robot |
| C | Walk, then standing ground kicks and air shots | 10–15 min | Whether the kicks work; real launch speed and direction; real strike torques |
| D | Rolled passes: receive, first-time pass, first touch | 10 min | Real detection of a moving ball; the three pass skills |
| E | Dribble, then kick out of the dribble | 5–10 min | The real dribble and its hand-overs |

**A matters most.** Commands with joint motion and no ground contact pin down the motors more cleanly than anything
else. The 2026-11-27 recording suggests the legs respond like about 0.55× the gains sent, but that can't be settled
without `BoosterLowCmd`.

**A. Hanging.**
1. Walk mode (`1`): step through forward, sideways and turning with `w` `s` `a` `d` `z` `x`, about 1 minute in all.
2. Each ball skill for about 30 s with no ball (`2` `3` `4` `5` `6` `7`). The kick skills may swing their legs: keep
   clear.

**B. Ball at measured spots.**
1. Walk mode at zero (`1`, `space`), head straight.
2. Mark the point between the feet. Place the ball straight ahead at 0.5, 1, 1.5, 2, 3, 4 and 5 m, then at 1 and 2 m
   about 30° left and right.
3. At each spot, hold 10 s with the robot still, then 10 s with it turning slowly on the spot (`z` / `x`).
4. Write down each position and the time, or say it on the video.

**C. Kicks.**
1. A minute of walking at about 0.3 and 0.5 m/s.
2. Ground kick (`4`): put the ball 0.3–0.8 m in front of the robot, within about 20° of straight ahead (as trained).
   - 5 kicks at 2.5 m/s straight ahead.
   - 5 at 4 m/s (`w` steps the command up).
   - 5 at 5.5 m/s, only if the earlier kicks were clean.
3. Return to walk (`1`) after each kick.
4. Air shot (`5`): the same at 2.5 and 4 m/s.
5. Rest the robot between sets: see section 4.

**D. Rolled passes.** Someone rolls the ball at the robot from 2, 3 and 5 m, both slow and firm passes.
- Receive (`2`): about 10 passes.
- First-time pass (`7`, back to the passer): about 5.
- First touch (`6`, to the left): about 5.

**E. Dribble.**
1. Ball at the feet, `3` (holds the ball still), then `w` up to 0.4–0.6 m/s.
2. Straight runs of 5–10 s, then gentle curves (`a` / `d`).
3. Once straight runs work, kick out of the dribble (`4`).

## 3. What to send back

- The `.nbs` **and** `.nbs.idx` of every session. Last time only the `.idx` of one recording arrived.
- The notes and videos.
- The NUbots commit or diff that ran.

From these, mjlab gets:

- the motor model: gains, delay, torque limits, the torque-speed curve;
- a perception model of the robot's Yolo, replacing the NUSim one the skills train on now;
- a check of how each skill behaves on the real robot.

## 4. Torque

**What we train with.** Training uses the motor ratings: hip pitch 68, hip roll 76, hip yaw 38.3, knee 112 and
ankles 38.3 N·m. rUNSWift train their K1 kick with the same numbers. On the robot they send PD targets with no torque
clip, and compare recorded torques with B-Human's clip afterwards (`kick_record_analyze.py`).

**What the skills use in mjlab.** The table gives the peak per episode, median over 512 episodes, in N·m. The
torques are brief: under about 1% of the time for the kicks, and up to 2.5% at the dribble's hip yaw.

| | Hip pitch | Hip roll | Hip yaw | Knee | Ankle pitch |
| --- | --- | --- | --- | --- | --- |
| B-Human's clip | 50 | 50 | 30 | 60 | 30 |
| Booster Studio's K1 sim | 30 | 35 | 20 | 40 | 20 |
| Kick v12, 4.5–7 m/s | 68 | 42 | 38 | 60 | 38 |
| Air shot v8 | 68 | 76 | 38 | 76 | 29 |
| First-time pass v8 | 57 | 52 | 38 | 53 | 36 |
| Receive v8 | 46 | 47 | 38 | 50 | 30 |
| Dribble v20 | 68 | 63 | 38 | 77 | 38 |

The robot's own torque estimate has reached 45 N·m at the knee and 38 at the ankle (2026-11-27), so B-Human's clip
is a protective choice rather than the motors' limit.

**Under B-Human's clip, with no retraining (mjlab):**
- kick speed ÷ command 1.01 → 0.97;
- air shot 0.89 → 0.85, peak height 0.58 → 0.53 m;
- receive and first-time pass unchanged;
- dribble 0.8 m circles 95% → 93%, but 0.5 m circles 89% → 72%.

Next in mjlab is a fine-tune of every skill with the torque limit randomized between B-Human's clip and the ratings,
plus a penalty above B-Human's clip. If those are ready before the session, use them instead; this file will say so.

**On the robot:**
- Rest between sets of 5 kicks.
- Feel the leg motors, or read the temperatures in the log afterwards.
- Stop if a leg motor runs hot.

## 5. Known risks, most likely first

- **Perception.** The skills train on a model of NUSim's Yolo. On the robot, Yolo runs at 30 Hz, but each detection
  arrives 140–180 ms after its image (NUSim: 50–80 ms). Session B measures this.
- **The dribble** is the least likely to work first time: the ball is close and often partly out of view.
- **Gains.** The legs may be softer than the gains sent (see A).
- **Surface.** Turf slows a rolling ball much more than NUSim's floor. This mostly affects passes and receives.
