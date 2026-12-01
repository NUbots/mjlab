K1 air shot v8, 800 iterations from v6's model_43292 (the air shot NUbots runs), 2026-12-01, scripts/dribbling/run_kicks_pam.sh.
Same setup as kick v12 (PAM v4 ball input, NUbots' joint clamp, ball contact randomization, power 4.5-7 m/s,
hand-over bank v2). Source logs/rsl_rl/k1_kick_air/2026-12-01_12-40-00/. Best by test: model_44091.

mjlab: speed / command 0.75 -> 0.89, peak height 0.48 -> 0.58 m; from hand-over states struck 89% -> 97-98%,
heading error 4.7 -> 1.6-1.9 deg. NUSim, real Yolo, motor model (24 shots): struck 23 -> 24, all within 10 deg, peak
height at 6 m/s from stand / dribble / receive / chain 0.67/0.19/0.47/0.10 -> 0.69/0.51/0.84/0.34 m, falls 0.
mjlab receive -> dribble -> shot: goals 20/40 -> 32/40. Torque: hip pitch 68 and hip roll 76 N*m (training limits) in every shot.
