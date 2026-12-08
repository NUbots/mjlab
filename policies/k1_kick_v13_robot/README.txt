Kick v13 (2026-12-07): v12 model_41292 (the kick NUbots runs) fine-tuned 800 iterations with PAM v5 (robot Yolo
timing) and MJLAB_K1_MOTOR=sysid, plus v12's recipe (scripts/dribbling/run_robot_finetunes.sh, run_kicks_pam.sh).
Under those conditions (test_k1_kicks_robot.log):
                        within 5 deg (2-4.5 / 4.5-7 m/s)  speed ratio   hand-over struck / heading err  falls
  v12 model_41292        92% / 89%                         1.00 / 0.86   93% / 5.3 deg                  0-1%
  v13 model_41700        95% / 94%                         1.15 / 1.01   97% / 3.6 deg                  0%
Slow kicks now come out ~15% faster than commanded.
