First touch v7 (2026-12-08): v6 model_27798 (the one NUbots runs) fine-tuned 800 iterations with PAM v5 (robot Yolo
timing) and MJLAB_K1_MOTOR=sysid, plus v6's recipe (scripts/dribbling/run_robot_finetunes.sh, run_kicks_pam.sh).
Under those conditions (test_k1_kicks_robot.log), ball 0.3 s after the touch:
                   within 20 deg  median err  ball within 1 m at 1.5 s  shin/knee  inside foot  falls (stand/walk)
  v6 model_27798    50%            20.2 deg    85%                       18%        55%          0% / 1%
  v7 model_28200    55%            17.3 deg    91%                       11%        67%          0% / 0%
Hand-over into the dribble: kept within 1 m for 6 s 84% -> 88% (that test uses dribble v20).
