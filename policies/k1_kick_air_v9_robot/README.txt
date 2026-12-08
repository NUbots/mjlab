Air shot v9 (2026-12-08): v8 model_44091 (the air shot NUbots runs) fine-tuned 800 iterations with PAM v5 (robot
Yolo timing) and MJLAB_K1_MOTOR=sysid, plus v8's recipe (scripts/dribbling/run_robot_finetunes.sh, run_kicks_pam.sh).
Under those conditions (test_k1_kicks_robot.log):
                        within 5 deg (2-4.5 / 4.5-7 m/s)  speed ratio   peak height    hand-over struck / heading  falls
  v8 model_44091         96% / 98%                         1.01 / 0.84   0.27 / 0.41 m  95% / 2.8 deg               0%
  v9 model_44890         99% / 98%                         1.09 / 0.89   0.33 / 0.50 m  99% / 1.8 deg               0%
Slow air shots now come out ~9% faster than commanded, and lift a little higher.
