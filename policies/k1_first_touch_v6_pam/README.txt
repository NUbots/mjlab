K1 directional first touch v6, 800 iterations from v5_aim's model_26999 (the first touch NUbots runs), 2026-12-01,
scripts/dribbling/run_kicks_pam.sh first_touch. MJLAB_K1_TOUCH_AIM=1, PAM v4 ball input, NUbots' joint clamp, ball
contact randomization. Source logs/rsl_rl/k1_first_touch/2026-12-01_14-06-10/. Best by test: model_27798.

mjlab (ball 0.3 s after the touch): heading error median 19.6 -> 12.5 deg, within 20 deg 51% -> 65%, speed / command
1.20 -> 1.02; touch -> dribble v20: falls 9% -> 4%, ball kept within 1 m for 6 s 82% -> 91%.
NUSim, real Yolo, motor model, passes from 3/5 m standing and walking (20): redirected 13 -> 17, within 20 deg 4/13 ->
6/17, falls 2 -> 1, ball lost on the dribble after 6 -> 3. Direction in NUSim is still poor (median errors 13-66 deg).
