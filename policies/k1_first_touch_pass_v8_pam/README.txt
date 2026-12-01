K1 first-time pass v8, 800 iterations from v6_long_more's model_34290 (the pass NUbots runs), 2026-12-01,
scripts/dribbling/run_kicks_pam.sh. PAM v4 ball input, NUbots' joint clamp, ball contact randomization.
Source logs/rsl_rl/k1_first_touch_pass/2026-12-01_13-23-53/. Best by test: model_35089.

mjlab (check_first_touch.py, ball 0.3 s after the touch): heading error median 11.9 -> 6.2 deg, within 20 deg 61% ->
83%, shin/knee touches 22% -> 8%; from a walk (check_handover_walk_skill.py) within 20 deg 51% -> 73%, falls 4% -> 0%.
NUSim, real Yolo, motor model, passes from 3/5 m standing and walking (20): passed 11 -> 15, within 20 deg 7/11 -> 12/15,
falls 0 -> 1.
