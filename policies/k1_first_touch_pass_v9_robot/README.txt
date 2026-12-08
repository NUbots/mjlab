First-time pass v9 (2026-12-08): v8 model_35089 (the one NUbots runs) fine-tuned 800 iterations with PAM v5 (robot
Yolo timing) and MJLAB_K1_MOTOR=sysid, plus v8's recipe (scripts/dribbling/run_robot_finetunes.sh, run_kicks_pam.sh).
Under those conditions (test_k1_kicks_robot.log), ball 0.3 s after the touch:
                   within 10 / 20 deg  median err  speed      shin/knee touch  walking-in: within 20 deg  falls
  v8 model_35089    51% / 66%           9.8 deg     0.64x      24%              64%                         0-1%
  v9 model_35888    55% / 73%           8.6 deg     0.69x      11%              67%                         0%
