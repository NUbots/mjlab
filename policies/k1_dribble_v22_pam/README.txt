K1 dribble v22, from v15_clip_gated's model_34299, 2026-11-30, scripts/dribbling/run_dribble_v22.sh. Ball input from the
first perception model fitted to NUSim's Yolo (policies/pam/nusim_pam_v1.pt), curves, tight turns, sprint, arms low,
gated, ball contact randomization. Source logs/rsl_rl/k1_dribble/2026-11-30_18-53-33/. Best by test: model_35100.

mjlab figure of eight with PAM input: 0.8 m circles 100%, 0.5 m 90%. NUSim with real Yolo at 0.6 m/s (24 circles over
0.8/0.6/0.5/0.4 m): 13/24, against 5/24 for v20 (the dribble NUbots runs); with the motor model and 500 Hz LowState 12/24;
with the true ball 7/8.
