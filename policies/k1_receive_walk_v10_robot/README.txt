Receive v10 (2026-12-07): v8 model_20000 (the receive NUbots runs) fine-tuned for 800 iterations with ball input
from PAM v5 (robot Yolo timing, 146-180 ms latency) and the motors fitted on the hanging robot (MJLAB_K1_MOTOR=sysid),
plus v8's recipe (scripts/dribbling/run_robot_finetunes.sh, run_receive_pam.sh).

check_receive_walk.py under those conditions (trapped and held, walking / standing starts, ~500 passes each):
  v8 model_20000 (deployed):  80% / 79%, first touch clearly inside 68% / 68%
  v10 model_20799 (picked):   83% / 87%, first touch clearly inside 78% / 80%
Per-checkpoint results: test_k1_receive_v10.log. Not yet tested in NUSim or on the robot.

Recheck on 8192 passes (2026-12-08, test_k1_receive_big.log): v8 78% / 83%, v10 81% / 84%, falls 0%.
Failure breakdown (receive_failures.py, test_k1_receive_failures.log): of the 17.5% not counted, 6.4% are stopped
in front without an inside-foot touch, 6.9% bounce loose or away, 2.8% never touched. On the full training pass set
(to 8 m, 3.5 m/s) 65% are trapped: wide (0.5-1 m) and short fast passes fail most.
