Dribble v26 (2026-12-07): v22 model_35100 (the dribble NUbots runs) fine-tuned for 1500 iterations on the first
robot data with motor commands (2026-12-04): ball input from PAM v5 (policies/pam/robot_timing_pam_v5.pt, PAM v4's
NUSim Yolo error model with the robot's Yolo timing, 146-180 ms latency) and the motors fitted on the hanging robot
(MJLAB_K1_MOTOR=sysid), plus v22's recipe (scripts/dribbling/run_robot_finetunes.sh, run_dribble_v22.sh).

mjlab figure of eight under those conditions (NUSim protocol, 1.6 s hold), 128 robots:
  v22 model_35100 (deployed):  0.8 m 48-67%, 0.5 m 24-39%
  v26 model_36100 (picked):    0.8 m 90%,    0.5 m 80%
Per-checkpoint sweep (32 robots): test_k1_dribble_v26.log; recheck: recheck_dribble_v26.log.
Not yet tested in NUSim (NUSim still has NUSim's Yolo timing) or on the robot.
