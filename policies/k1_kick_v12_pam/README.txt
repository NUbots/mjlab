K1 ground kick v12, 800 iterations from v10's model_40493 (the kick NUbots runs), 2026-12-01, scripts/dribbling/run_kicks_pam.sh.
Ball input from the perception model fitted to NUSim's Yolo (policies/pam/nusim_pam_v4.pt), joint targets clamped as
NUbots clamps them (MJLAB_K1_CLAMP_TARGETS=1), ball contacts randomized (MJLAB_K1_BALL_DR=1), power 4.5-7 m/s, starts
from hand-over bank v2 (dribble v20 60%, receive v8 25%, first touch v5aim 15%).
Source logs/rsl_rl/k1_kick_power/2026-12-01_11-51-32/. Best by test: model_41292.

mjlab: speed / command 0.88 -> 1.01 (4.5-7 m/s); from hand-over states struck 88% -> 96-97%, heading error 7.4 -> 3.4-4.5 deg.
NUSim, real Yolo, motor model, 3/6 m/s from stand, dribble, receive, chain (24 kicks): struck 21 -> 24, within 10 deg
13/21 -> 22/24, falls 1 -> 0; speed at 6 m/s 0.76-0.87x. mjlab receive -> dribble -> shot: goals 21/40 -> 34/40.
Torque: peaks at the training limits (hip pitch 68, hip yaw and ankle pitch 38 N*m) in nearly every kick.
