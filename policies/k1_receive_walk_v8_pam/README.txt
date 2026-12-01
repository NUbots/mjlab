K1 receive v8, 800 iterations from v5's model_19500 (the receive NUbots runs), 2026-12-01, scripts/dribbling/run_receive_pam.sh.
Ball input from the perception alignment model fitted to NUSim's Yolo (policies/pam/nusim_pam_v4.pt: inlier/outlier
error mixture, matches Yolo's ray and position error at every range, data from rolled passes to 6 m), joint targets
clamped as NUbots clamps them (MJLAB_K1_CLAMP_TARGETS=1), ball contacts randomized (MJLAB_K1_BALL_DR=1).
Source logs/rsl_rl/k1_receive_walk/2026-12-01_08-19-04/. Best by test: model_20000.

mjlab, with the same ball input (check_receive_walk.py): trapped and held, walking / standing starts
  v5 model_19500: 86% / 89%, falls 1-2%      v8 model_20000: 90% / 95%, falls 0%
NUSim with real Yolo, NUSim motor model on and 500 Hz LowState (scripts/dribbling/nusim_receive.sh, 40 identical passes,
  10 each from 2/3/4/6 m, arriving at 1.5-2.5 m/s, trapped = mjlab's ReceiveCommand trap held 0.5 s):
  v5 model_19500: 10/10, 9/10, 9/10, 5/10 = 33/40 (82%), falls 0
  v8 model_20000: 10/10, 9/10, 9/10, 9/10 = 37/40 (92%), falls 0
Receive -> dribble v20 hand-over (check_receive_to_dribble.py): unchanged (falls 0%, ball kept 99%, 0.93 m/s).
